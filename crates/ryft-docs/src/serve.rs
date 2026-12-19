//! The `serve` command: a local preview of the built site under the deployed `/ryft/` prefix.
//!
//! The server answers `GET` and `HEAD` requests for files under the site root, redirects a directory requested without
//! its trailing slash as static hosts do, and answers a missing file with the book's own 404 page. It serves each
//! connection on its own thread. The standard library listens with a queue of at least 128 pending connections, which
//! covers the ten or so files that a page requests at once. A queue of five reset some of those connections on a busy
//! machine, and a page then loaded without one of its scripts.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::thread;
use std::time::Duration;

use crate::book::{self, SITE_PREFIX};
use crate::{Error, Options, Repository, percent_decode};

/// The longest request head that the server reads.
const REQUEST_LIMIT: usize = 64 * 1024;

/// Builds the site unless `--no-build` is given, then serves it until the process is stopped.
pub(crate) fn serve(repository: &Repository, options: &Options) -> Result<(), Error> {
    let site = if options.no_build() {
        options.work_directory(repository)?.join("site")
    } else {
        book::build(repository, options)?
    };
    if !site.join(SITE_PREFIX).is_dir() {
        return Err(Error::check(format!(
            "there is no site at {}. Run `serve` without `--no-build` first",
            site.join(SITE_PREFIX).display(),
        )));
    }
    let listener = TcpListener::bind(("127.0.0.1", options.port()))
        .map_err(|error| Error::check(format!("cannot listen on port {}: {error}", options.port())))?;
    println!("serving http://127.0.0.1:{}/{SITE_PREFIX}/ (Ctrl-C to stop)", options.port());
    serve_connections(&listener, &site);
    Ok(())
}

/// Answers every connection that `listener` accepts, each on its own thread.
fn serve_connections(listener: &TcpListener, site: &Path) {
    for stream in listener.incoming() {
        // A connection that fails before it is accepted concerns only that client.
        let Ok(stream) = stream else {
            continue;
        };
        let site = site.to_path_buf();
        thread::spawn(move || handle(stream, &site));
    }
}

/// Reads one request from `stream` and writes the response. Errors end the connection and concern only that client.
fn handle(mut stream: TcpStream, site: &Path) {
    if stream.set_read_timeout(Some(Duration::from_secs(10))).is_err() {
        return;
    }
    let mut reader = BufReader::new(&stream);
    let mut head = String::new();
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let end = line == "\r\n" || line == "\n";
        head.push_str(&line);
        if end || head.len() > REQUEST_LIMIT {
            break;
        }
    }
    let request_line = head.lines().next().unwrap_or("");
    let (status, content_type, location, body) = respond(site, request_line);
    let reason = match status {
        200 => "OK",
        301 => "Moved Permanently",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Not Implemented",
    };
    let mut response = format!("HTTP/1.0 {status} {reason}\r\nServer: ryft-docs\r\nContent-Type: {content_type}\r\n");
    if let Some(location) = location {
        response.push_str(&format!("Location: {location}\r\n"));
    }
    response.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
    let head_only = request_line.starts_with("HEAD ");
    // A `TcpStream` is not buffered, so the response is sent once it is written. The client may close the connection
    // early, which concerns only that client, so a write error ends the response.
    if stream.write_all(response.as_bytes()).is_ok() && !head_only {
        stream.write_all(&body).ok();
    }
}

/// Returns the status, content type, redirect location and body that answer `request_line`.
fn respond(site: &Path, request_line: &str) -> (u16, &'static str, Option<String>, Vec<u8>) {
    let text = |message: &str| message.as_bytes().to_vec();
    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return (400, "text/plain; charset=utf-8", None, text("bad request\n"));
    };
    if method != "GET" && method != "HEAD" {
        return (501, "text/plain; charset=utf-8", None, text("only GET and HEAD are supported\n"));
    }
    let (target, query) = match target.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (target.split('#').next().unwrap(), None),
    };
    let decoded = percent_decode(target);

    // Like Python's `http.server`, ignore empty, `.` and `..` components, so no request leaves the site.
    let mut path = site.to_path_buf();
    for component in decoded.split('/') {
        if !component.is_empty() && component != "." && component != ".." && !component.contains('\\') {
            path.push(component);
        }
    }
    if path.is_dir() {
        if !decoded.ends_with('/') {
            let location = match query {
                Some(query) => format!("{target}/?{query}"),
                None => format!("{target}/"),
            };
            return (301, "text/plain; charset=utf-8", Some(location), Vec::new());
        }
        path.push("index.html");
    }
    match std::fs::read(&path) {
        Ok(body) if path.is_file() => (200, content_type(&path), None, body),
        _ => not_found(site),
    }
}

/// Returns the book's 404 page, or a plain message when the site has none.
fn not_found(site: &Path) -> (u16, &'static str, Option<String>, Vec<u8>) {
    match std::fs::read(site.join(SITE_PREFIX).join("404.html")) {
        Ok(body) => (404, "text/html; charset=utf-8", None, body),
        Err(_) => (404, "text/plain; charset=utf-8", None, b"not found\n".to_vec()),
    }
}

/// Returns the content type of a file by its extension.
fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|extension| extension.to_str()).unwrap_or("") {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "txt" | "md" | "toml" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::path::PathBuf;

    use pretty_assertions::assert_eq;
    use tempfile::TempDir;

    use super::*;

    /// Returns the site directory that a test serves: `ryft/index.html`, `ryft/404.html` and `ryft/nested/page.html`.
    fn test_site() -> (TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join(SITE_PREFIX);
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("index.html"), "<p>index</p>").unwrap();
        std::fs::write(root.join("404.html"), "<p>missing</p>").unwrap();
        std::fs::write(root.join("nested").join("page.html"), "<p>page</p>").unwrap();
        std::fs::write(root.join("guide.css"), "p {}").unwrap();
        let site = directory.path().to_path_buf();
        (directory, site)
    }

    #[test]
    fn test_respond() {
        let (_directory, site) = test_site();
        assert_eq!(
            respond(&site, "GET /ryft/index.html HTTP/1.1"),
            (200, "text/html; charset=utf-8", None, b"<p>index</p>".to_vec())
        );
        assert_eq!(respond(&site, "GET /ryft/ HTTP/1.1").3, b"<p>index</p>");
        assert_eq!(respond(&site, "GET /ryft/guide.css?v=1 HTTP/1.1").1, "text/css; charset=utf-8");
        assert_eq!(respond(&site, "HEAD /ryft/nested/page.html HTTP/1.1").0, 200);
        assert_eq!(respond(&site, "GET /ryft/nested%2Fpage.html HTTP/1.1").3, b"<p>page</p>");

        // A directory without its trailing slash redirects, as static hosts do.
        assert_eq!(
            respond(&site, "GET /ryft HTTP/1.1"),
            (301, "text/plain; charset=utf-8", Some("/ryft/".to_string()), Vec::new())
        );

        // Missing pages, pages without the prefix and attempts to leave the site get the book's 404 page.
        for request in ["GET /ryft/missing.html HTTP/1.1", "GET /index.html HTTP/1.1", "GET /../../etc/passwd HTTP/1.1"]
        {
            assert_eq!(respond(&site, request), (404, "text/html; charset=utf-8", None, b"<p>missing</p>".to_vec()));
        }
        assert_eq!(respond(&site, "POST /ryft/ HTTP/1.1").0, 501);
        assert_eq!(respond(&site, "").0, 400);
    }

    #[test]
    fn test_serve_connections() {
        let (_directory, site) = test_site();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let served = site.clone();
        thread::spawn(move || serve_connections(&listener, &served));

        // Several requests at once, as a page makes them.
        let clients = (0..16)
            .map(|index| {
                thread::spawn(move || {
                    let mut stream = TcpStream::connect(address).unwrap();
                    let path = if index % 2 == 0 { "/ryft/index.html" } else { "/ryft/gone.html" };
                    stream.write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes()).unwrap();
                    let mut response = String::new();
                    stream.read_to_string(&mut response).unwrap();
                    response
                })
            })
            .collect::<Vec<_>>();
        for (index, client) in clients.into_iter().enumerate() {
            let response = client.join().unwrap();
            if index % 2 == 0 {
                assert!(response.starts_with("HTTP/1.0 200 OK\r\n"));
                assert!(response.ends_with("\r\n\r\n<p>index</p>"));
            } else {
                assert!(response.starts_with("HTTP/1.0 404 Not Found\r\n"));
                assert!(response.ends_with("\r\n\r\n<p>missing</p>"));
            }
        }
    }
}
