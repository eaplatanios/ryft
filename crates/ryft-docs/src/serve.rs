//! The `serve` command, which previews the built site locally under the deployed `/ryft/` prefix.
//!
//! The server answers `GET` and `HEAD` requests for files under the site root, redirects a directory requested without
//! its trailing slash as static hosts do, and answers a missing file with the book's own 404 page. It serves each
//! connection on its own thread. The standard library listens with a queue of at least 128 pending connections, which
//! covers the ten or so files that a page requests at once. With a shorter queue, a busy machine resets some of those
//! connections, and the page then loads without one of its scripts.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::thread;
use std::time::Duration;

use crate::book::{self, SITE_DIRECTORY, SITE_PREFIX};
use crate::{Error, Options, Repository, percent_decode};

/// The loopback address that the server listens on, so that only this machine can reach the preview.
const ADDRESS: &str = "127.0.0.1";

/// The longest request head that the server reads.
const REQUEST_HEAD_LIMIT: usize = 64 * 1024;

/// How long the server waits for each read of a request before it answers what it has.
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// The content type of plain text responses and text files.
const PLAIN_TEXT: &str = "text/plain; charset=utf-8";

/// Builds the site unless `--no-build` is given, then serves it until the process is stopped.
pub(crate) fn serve(repository: &Repository, options: &Options) -> Result<(), Error> {
    let site = if options.no_build() {
        options.work_directory(repository)?.join(SITE_DIRECTORY)
    } else {
        book::build(repository, options)?
    };
    if !site.join(SITE_PREFIX).is_dir() {
        return Err(Error::check(format!(
            "there is no site at `{}`, so run `serve` without `--no-build` first",
            site.join(SITE_PREFIX).display(),
        )));
    }
    // All build commands have finished. Let Ctrl-C stop the server even while it blocks on an idle listener.
    #[cfg(unix)]
    {
        crate::process::defer_interrupts(false)?;
        if crate::process::interrupted_status().is_some() {
            return Ok(());
        }
    }
    let listener = TcpListener::bind((ADDRESS, options.port()))
        .map_err(|error| Error::check(format!("cannot listen on port {}: {error}", options.port())))?;
    println!("serving http://{ADDRESS}:{}/{SITE_PREFIX}/ (Ctrl-C to stop)", options.port());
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

        // An error ends the connection. It concerns only that client, which may have closed the connection early, and
        // there is nobody to report it to, so the thread ends with it.
        thread::spawn(move || handle(stream, &site));
    }
}

/// Reads one request from `stream` and writes the response.
///
/// # Errors
///
/// Returns the error that ended the connection early, which concerns only that client.
fn handle(mut stream: TcpStream, site: &Path) -> std::io::Result<()> {
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    let mut reader = BufReader::new(&stream);
    let mut head = String::new();
    loop {
        // A read that fails or times out ends the head, and the request line received so far is answered.
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let end = line == "\r\n" || line == "\n";
        head.push_str(&line);
        if end || head.len() > REQUEST_HEAD_LIMIT {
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
        501 => "Not Implemented",
        _ => unreachable!(),
    };
    let location = location.map_or(String::new(), |location| format!("Location: {location}\r\n"));
    let response = format!(
        "HTTP/1.0 {status} {reason}\r\nServer: ryft-docs\r\nContent-Type: {content_type}\r\n{location}\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len(),
    );

    // A `TcpStream` is not buffered, so the response is sent once it is written.
    stream.write_all(response.as_bytes())?;
    if !request_line.starts_with("HEAD ") {
        stream.write_all(&body)?;
    }
    Ok(())
}

/// Returns the status, content type, redirect location and body that answer `request_line`.
fn respond(site: &Path, request_line: &str) -> (u16, &'static str, Option<String>, Vec<u8>) {
    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return (400, PLAIN_TEXT, None, b"bad request\n".to_vec());
    };
    if method != "GET" && method != "HEAD" {
        return (501, PLAIN_TEXT, None, b"only GET and HEAD are supported\n".to_vec());
    }
    let (target, query) = match target.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (target.split('#').next().unwrap(), None),
    };
    let decoded = percent_decode(target);

    // Empty, `.` and `..` components and components that contain `\` are dropped, so no request leaves the site.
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
            return (301, PLAIN_TEXT, Some(location), Vec::new());
        }
        path.push("index.html");
    }
    match std::fs::read(&path) {
        Ok(body) if path.is_file() => (200, content_type(&path), None, body),

        // A missing file gets the book's 404 page, or a plain message when the site has none.
        _ => match std::fs::read(site.join(SITE_PREFIX).join("404.html")) {
            Ok(body) => (404, "text/html; charset=utf-8", None, body),
            Err(_) => (404, PLAIN_TEXT, None, b"not found\n".to_vec()),
        },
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
        "txt" | "md" | "toml" => PLAIN_TEXT,
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::net::SocketAddr;

    use pretty_assertions::assert_eq;
    use tempfile::TempDir;

    use super::*;

    /// How long a test client waits for each read of a response before it fails.
    const CLIENT_TIMEOUT: Duration = Duration::from_secs(10);

    /// Returns a site directory that holds `ryft/index.html`, `ryft/404.html`, `ryft/guide.css` and
    /// `ryft/nested/page.html`.
    fn site() -> TempDir {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join(SITE_PREFIX);
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("index.html"), "<p>index</p>").unwrap();
        std::fs::write(root.join("404.html"), "<p>missing</p>").unwrap();
        std::fs::write(root.join("nested").join("page.html"), "<p>page</p>").unwrap();
        std::fs::write(root.join("guide.css"), "p {}").unwrap();
        directory
    }

    /// Sends the request `text` to the server at `address` and returns the whole response.
    fn request(address: SocketAddr, text: &str) -> String {
        let mut stream = TcpStream::connect(address).unwrap();
        stream.set_read_timeout(Some(CLIENT_TIMEOUT)).unwrap();
        stream.write_all(text.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn test_serve_connections() {
        let directory = site();
        let listener = TcpListener::bind((ADDRESS, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let served = directory.path().to_path_buf();
        thread::spawn(move || serve_connections(&listener, &served));

        // Several requests at once, as a page makes them.
        let clients = (0..16)
            .map(|index| {
                thread::spawn(move || {
                    let path = if index % 2 == 0 { "/ryft/index.html" } else { "/ryft/gone.html" };
                    request(address, &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"))
                })
            })
            .collect::<Vec<_>>();
        for (index, client) in clients.into_iter().enumerate() {
            let expected = if index % 2 == 0 {
                "HTTP/1.0 200 OK\r\nServer: ryft-docs\r\nContent-Type: text/html; charset=utf-8\r\n\
                 Content-Length: 12\r\nConnection: close\r\n\r\n<p>index</p>"
            } else {
                "HTTP/1.0 404 Not Found\r\nServer: ryft-docs\r\nContent-Type: text/html; charset=utf-8\r\n\
                 Content-Length: 14\r\nConnection: close\r\n\r\n<p>missing</p>"
            };
            assert_eq!(client.join().unwrap(), expected);
        }
    }

    #[test]
    fn test_handle() {
        let directory = site();
        let listener = TcpListener::bind((ADDRESS, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let served = directory.path().to_path_buf();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                handle(stream, &served).unwrap();
            }
        });

        // A redirect carries its location.
        assert_eq!(
            request(address, "GET /ryft?x=1 HTTP/1.1\r\n\r\n"),
            "HTTP/1.0 301 Moved Permanently\r\nServer: ryft-docs\r\nContent-Type: text/plain; charset=utf-8\r\n\
             Location: /ryft/?x=1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );

        // A `HEAD` response has the headers of the `GET` response and no body.
        assert_eq!(
            request(address, "HEAD /ryft/nested/page.html HTTP/1.1\r\n\r\n"),
            "HTTP/1.0 200 OK\r\nServer: ryft-docs\r\nContent-Type: text/html; charset=utf-8\r\n\
             Content-Length: 11\r\nConnection: close\r\n\r\n",
        );
        server.join().unwrap();
    }

    #[test]
    fn test_respond() {
        let directory = site();
        let site = directory.path();
        let index = (200, "text/html; charset=utf-8", None, b"<p>index</p>".to_vec());
        let page = (200, "text/html; charset=utf-8", None, b"<p>page</p>".to_vec());
        assert_eq!(respond(site, "GET /ryft/index.html HTTP/1.1"), index);
        assert_eq!(respond(site, "GET /ryft/ HTTP/1.1"), index);
        assert_eq!(
            respond(site, "GET /ryft/guide.css?v=1 HTTP/1.1"),
            (200, "text/css; charset=utf-8", None, b"p {}".to_vec())
        );
        assert_eq!(respond(site, "HEAD /ryft/nested/page.html HTTP/1.1"), page);
        assert_eq!(respond(site, "GET /ryft/nested%2Fpage.html HTTP/1.1"), page);

        // A directory without its trailing slash redirects, as static hosts do, and keeps the query.
        assert_eq!(respond(site, "GET /ryft HTTP/1.1"), (301, PLAIN_TEXT, Some("/ryft/".to_string()), Vec::new()));
        assert_eq!(
            respond(site, "GET /ryft/nested?x=1 HTTP/1.1"),
            (301, PLAIN_TEXT, Some("/ryft/nested/?x=1".to_string()), Vec::new()),
        );

        // Missing pages, pages without the prefix and attempts to leave the site get the book's 404 page.
        let missing = (404, "text/html; charset=utf-8", None, b"<p>missing</p>".to_vec());
        assert_eq!(respond(site, "GET /ryft/missing.html HTTP/1.1"), missing);
        assert_eq!(respond(site, "GET /index.html HTTP/1.1"), missing);
        assert_eq!(respond(site, "GET /../../etc/passwd HTTP/1.1"), missing);

        assert_eq!(
            respond(site, "POST /ryft/ HTTP/1.1"),
            (501, PLAIN_TEXT, None, b"only GET and HEAD are supported\n".to_vec()),
        );
        assert_eq!(respond(site, ""), (400, PLAIN_TEXT, None, b"bad request\n".to_vec()));
    }

    #[test]
    fn test_respond_without_404_page() {
        let directory = site();
        std::fs::remove_file(directory.path().join(SITE_PREFIX).join("404.html")).unwrap();
        assert_eq!(
            respond(directory.path(), "GET /ryft/missing.html HTTP/1.1"),
            (404, PLAIN_TEXT, None, b"not found\n".to_vec()),
        );
    }

    #[test]
    fn test_content_type() {
        assert_eq!(content_type(Path::new("index.html")), "text/html; charset=utf-8");
        assert_eq!(content_type(Path::new("theme/guide.js")), "text/javascript; charset=utf-8");
        assert_eq!(content_type(Path::new("fonts/KaTeX_Main-Regular.woff2")), "font/woff2");
        assert_eq!(content_type(Path::new("cases.toml")), PLAIN_TEXT);
        assert_eq!(content_type(Path::new("archive")), "application/octet-stream");
    }
}
