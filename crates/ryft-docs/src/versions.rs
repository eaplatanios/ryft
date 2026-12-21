//! The released books that the site carries beside the development book, and the version manifest and index that the
//! version selector of `docs/theme/guide.js` reads.
//!
//! A release build packages its book as `ryft-guide-v<version>.tar.gz`, which the `v<version>` release keeps as an
//! asset. `docs/versions.toml` lists the retained versions, newest first, each with the SHA-256 digest of its bundle.
//! Every deployment replaces the whole site, so `build --versions` verifies each bundle against that digest and
//! extracts it under `/ryft/v<version>/`. It then writes `/ryft/versions.json` for the selector and
//! `/ryft/versions.html` for readers without a script, before the build checks the size of the whole
//! site against its budget.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::api::{ARCHIVE_PREFIX, archive_url, sha256};
use crate::html::encode;
use crate::{Error, Options, Repository, write_json};

/// The file beside a release book's chapters that describes the release, for readers of a downloaded book and for the
/// deployment, which reads it back from each bundle.
pub(crate) const RELEASE_MANIFEST_FILE: &str = "manifest.json";

/// The file at the root of the development site that lists every book of the site, for the version selector.
pub(crate) const VERSIONS_MANIFEST_FILE: &str = "versions.json";

/// The page at the root of the development site that lists every book of the site, for readers without a script and
/// for chapters that a version does not have.
pub(crate) const VERSIONS_INDEX_FILE: &str = "versions.html";

/// The `schema` of [`VERSIONS_MANIFEST_FILE`]. A released book reads the manifest of every later deployment, so a
/// change that such a book could misread needs a new schema.
const VERSIONS_SCHEMA: u32 = 1;

/// The anchor of the development book in [`VERSIONS_INDEX_FILE`]. Each released book has its tag as its anchor.
const DEVELOPMENT_ANCHOR: &str = "development";

/// The contents of [`RELEASE_MANIFEST_FILE`], which `build --release` writes and `build --versions` reads back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ReleaseManifest {
    /// The version of the facade package, which names the release.
    pub(crate) version: String,

    /// The tag of the release, `v<version>`.
    pub(crate) tag: String,

    /// The commit that the book documents.
    pub(crate) commit: String,

    /// Whether the working tree differed from that commit when the book was built.
    pub(crate) dirty: bool,

    /// Whether the book is a preview, which skipped the checks of the tag and of the working tree.
    pub(crate) preview: bool,

    /// The pinned toolchain of the release.
    pub(crate) toolchain: String,

    /// The version of each publishable package, by package name.
    pub(crate) packages: BTreeMap<String, String>,

    /// The page of each chapter, relative to the book root, in the order of `SUMMARY.md`.
    pub(crate) chapters: Vec<String>,
}

/// The released books that `docs/versions.toml` retains, newest first.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Versions {
    /// The retained versions, newest first.
    retained: Vec<RetainedVersion>,
}

/// One retained version of `docs/versions.toml`.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RetainedVersion {
    /// The released version, without the `v` of its tag.
    version: String,

    /// The SHA-256 digest of the version's `ryft-guide-v<version>.tar.gz`, in lowercase hexadecimal.
    sha256: String,
}

impl Versions {
    /// Reads the list of retained versions at `path`.
    ///
    /// # Errors
    ///
    /// Fails when the file is not valid, when a version is not of the form `<major>.<minor>.<patch>` with an optional
    /// pre-release, when a digest is not 64 lowercase hexadecimal digits, or when the versions are not listed newest
    /// first without repetition.
    pub(crate) fn load(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(Error::io(path))?;
        Self::parse(&text, &path.display().to_string())
    }

    /// Parses the list of retained versions `text`, which `location` names in errors.
    fn parse(text: &str, location: &str) -> Result<Self, Error> {
        /// The contents of `docs/versions.toml`.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct VersionsRecord {
            /// The retained versions, newest first.
            #[serde(default)]
            versions: Vec<RetainedVersion>,
        }

        let record: VersionsRecord =
            toml::from_str(text).map_err(|error| Error::check(format!("`{location}` is not valid: {error}")))?;
        let mut previous: Option<&RetainedVersion> = None;
        for retained in &record.versions {
            let Some(key) = version_key(&retained.version) else {
                return Err(Error::check(format!(
                    "`{location}` lists the version `{}`, which is not of the form `<major>.<minor>.<patch>`",
                    retained.version,
                )));
            };
            if retained.sha256.len() != 64
                || !retained.sha256.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Err(Error::check(format!(
                    "`{location}` gives version {} the digest `{}`, which is not 64 lowercase hexadecimal digits",
                    retained.version, retained.sha256,
                )));
            }
            if let Some(previous) = previous
                && version_key(&previous.version).is_some_and(|newer| newer <= key)
            {
                return Err(Error::check(format!(
                    "`{location}` lists version {} after {}, and it must list each version once, newest first",
                    retained.version, previous.version,
                )));
            }
            previous = Some(retained);
        }
        Ok(Self { retained: record.versions })
    }

    /// Returns whether no released version is retained.
    pub(crate) fn is_empty(&self) -> bool {
        self.retained.is_empty()
    }

    /// Returns the oldest retained version, which is the one to retire when the site outgrows its budget.
    pub(crate) fn oldest(&self) -> Option<&str> {
        self.retained.last().map(|retained| retained.version.as_str())
    }
}

/// Returns the name of the bundle of the release book tagged `tag` (e.g., `ryft-guide-v0.0.4.tar.gz`).
pub(crate) fn bundle_name(tag: &str) -> String {
    format!("ryft-guide-{tag}.tar.gz")
}

/// Returns a key that orders versions from oldest to newest, or `None` for a version that is not of the form
/// `<major>.<minor>.<patch>` with an optional `-<pre-release>`. A pre-release comes before its release, and
/// pre-releases of one version compare as text.
fn version_key(version: &str) -> Option<(u64, u64, u64, bool, &str)> {
    let (core, pre_release) = match version.split_once('-') {
        Some((core, pre_release)) => (core, Some(pre_release)),
        None => (version, None),
    };
    if pre_release.is_some_and(|pre_release| {
        pre_release.is_empty()
            || !pre_release.chars().all(|character| character.is_ascii_alphanumeric() || ".-".contains(character))
    }) {
        return None;
    }
    let mut numbers = core.split('.').map(|number| {
        if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        number.parse::<u64>().ok()
    });
    let (Some(Some(major)), Some(Some(minor)), Some(Some(patch)), None) =
        (numbers.next(), numbers.next(), numbers.next(), numbers.next())
    else {
        return None;
    };
    Some((major, minor, patch, pre_release.is_none(), pre_release.unwrap_or_default()))
}

/// Inserts the book of each version that `versions` retains into the development site at `root`, which is deployed at
/// `/<site_root>/`, and writes [`VERSIONS_MANIFEST_FILE`] and [`VERSIONS_INDEX_FILE`] there. `commit` and `chapters`
/// describe the development book. Returns the tags of the inserted books, whose directories the link check of the
/// development book skips.
///
/// Each bundle must be `ryft-guide-v<version>.tar.gz` in the directory of `--bundles-dir`, with the digest that
/// `versions` records, and must hold only the book under `v<version>/`. A publication build rejects a bundle that was
/// built as a preview or from a working tree with changes, because only the book of the tagged code may be deployed.
///
/// # Errors
///
/// Fails when a bundle is missing, differs from its digest, holds anything outside its book or describes another
/// version, or when the written manifest names a path that the site does not have.
pub(crate) fn assemble(
    options: &Options,
    root: &Path,
    site_root: &str,
    versions: &Versions,
    commit: &str,
    chapters: &[String],
) -> Result<Vec<String>, Error> {
    /// The contents of [`VERSIONS_MANIFEST_FILE`].
    #[derive(Serialize)]
    struct VersionsManifest<'o> {
        schema: u32,
        development: DevelopmentEntry<'o>,
        versions: Vec<VersionEntry<'o>>,
    }

    /// The development book in [`VersionsManifest`].
    #[derive(Serialize)]
    struct DevelopmentEntry<'o> {
        path: String,
        commit: &'o str,
        chapters: &'o [String],
    }

    /// A released book in [`VersionsManifest`].
    #[derive(Serialize)]
    struct VersionEntry<'o> {
        version: &'o str,
        path: String,
        tag: &'o str,
        commit: &'o str,
        chapters: &'o [String],
        packages: &'o BTreeMap<String, String>,
        reference: String,
    }

    let mut released = Vec::new();
    if !versions.is_empty() {
        let Some(bundles) = options.bundles_directory() else {
            return Err(Error::check(format!(
                "the list of versions retains {} released books, so pass `--bundles-dir` with their bundles",
                versions.retained.len(),
            )));
        };
        for retained in &versions.retained {
            let manifest = insert_bundle(options, retained, bundles, root)?;
            if manifest.preview || manifest.dirty {
                let state = if manifest.preview { "a preview" } else { "from a working tree with changes" };
                if options.publish() {
                    return Err(Error::check(format!(
                        "the bundle of version {} was built as {state}, so it must not be published. Build it with \
                         `--release` from the clean tag",
                        retained.version,
                    )));
                }
                println!(
                    "  --  the bundle of version {} was built as {state}, which a publication build rejects",
                    retained.version,
                );
            }
            released.push(manifest);
        }
    }

    let manifest = VersionsManifest {
        schema: VERSIONS_SCHEMA,
        development: DevelopmentEntry { path: format!("/{site_root}/"), commit, chapters },
        versions: released
            .iter()
            .map(|release| VersionEntry {
                version: &release.version,
                path: format!("/{site_root}/{}/", release.tag),
                tag: &release.tag,
                commit: &release.commit,
                chapters: &release.chapters,
                packages: &release.packages,
                reference: archive_url(&format!("{ARCHIVE_PREFIX}{}", release.tag), &release.tag),
            })
            .collect(),
    };
    write_json(&root.join(VERSIONS_MANIFEST_FILE), &manifest)?;
    let index = root.join(VERSIONS_INDEX_FILE);
    std::fs::write(&index, index_page(commit, &released)).map_err(Error::io(&index))?;
    validate_manifest(root, site_root)?;
    println!(
        "  ok  the site carries {} released books beside the development book, listed in `{VERSIONS_MANIFEST_FILE}` \
         and `{VERSIONS_INDEX_FILE}`",
        released.len(),
    );
    Ok(released.into_iter().map(|release| release.tag).collect())
}

/// Verifies the bundle of `retained` in `bundles` against its digest, extracts it into `root` and returns its manifest.
fn insert_bundle(
    options: &Options,
    retained: &RetainedVersion,
    bundles: &Path,
    root: &Path,
) -> Result<ReleaseManifest, Error> {
    let tag = format!("v{}", retained.version);
    let archive = bundles.join(bundle_name(&tag));
    if !archive.is_file() {
        return Err(Error::check(format!(
            "`{}` does not exist. Download it from the assets of the `{tag}` release",
            archive.display(),
        )));
    }
    let digest = sha256(&archive, options)?;
    if digest != retained.sha256 {
        return Err(Error::check(format!(
            "`{}` has the SHA-256 digest {digest}, and the list of versions records {} for version {}",
            archive.display(),
            retained.sha256,
            retained.version,
        )));
    }
    let book = root.join(&tag);
    if book.exists() {
        return Err(Error::check(format!(
            "the development book already has `{tag}`, so the released book cannot be inserted there",
        )));
    }
    unpack_bundle(&archive, root, &tag)?;

    let path = book.join(RELEASE_MANIFEST_FILE);
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let manifest: ReleaseManifest = serde_json::from_str(&text)
        .map_err(|error| Error::check(format!("`{tag}/{RELEASE_MANIFEST_FILE}` is not valid: {error}")))?;
    if manifest.version != retained.version || manifest.tag != tag {
        return Err(Error::check(format!(
            "the bundle of version {} describes version {} with tag `{}`",
            retained.version, manifest.version, manifest.tag,
        )));
    }
    Ok(manifest)
}

/// Extracts the release bundle at `archive` into `root`. Every entry must be a file or a directory under `tag/`.
fn unpack_bundle(archive: &Path, root: &Path, tag: &str) -> Result<(), Error> {
    let file = std::fs::File::open(archive).map_err(Error::io(archive))?;
    let mut bundle = tar::Archive::new(flate2::read::GzDecoder::new(file));
    for entry in bundle.entries().map_err(Error::io(archive))? {
        let mut entry = entry.map_err(Error::io(archive))?;
        let path = entry.path().map_err(Error::io(archive))?.into_owned();
        let mut components = path.components();
        let inside = components.next() == Some(Component::Normal(tag.as_ref()))
            && components.all(|component| matches!(component, Component::Normal(_)));
        let kind = entry.header().entry_type();
        if !inside || !(kind.is_file() || kind.is_dir()) {
            return Err(Error::check(format!(
                "`{}` holds `{}`, and a release bundle may hold only files and directories under `{tag}/`",
                archive.display(),
                path.display(),
            )));
        }
        entry.unpack_in(root).map_err(Error::io(archive))?;
    }
    Ok(())
}

/// Returns [`VERSIONS_INDEX_FILE`], which lists the development book of `commit` and each `released` book, newest
/// first. Each row has the anchor that the version selector links to when a version does not have the current chapter.
fn index_page(commit: &str, released: &[ReleaseManifest]) -> String {
    let url = Repository::URL;
    let mut rows = format!(
        "<tr id=\"{DEVELOPMENT_ANCHOR}\"><td><a href=\"index.html\">Development</a></td>\
         <td>Commit <a href=\"{url}/commit/{commit}\"><code>{commit}</code></a> of <code>main</code>, installed from \
         the repository at that commit</td><td>Pages of the <a href=\"api/index.html\">API reference</a> on this \
         site</td></tr>\n",
    );
    for release in released {
        let (version, tag, commit) = (encode(&release.version), encode(&release.tag), encode(&release.commit));
        let reference = archive_url(&format!("{ARCHIVE_PREFIX}{tag}"), &tag);
        writeln!(
            rows,
            "<tr id=\"{tag}\"><td><a href=\"{tag}/index.html\">Ryft {version}</a></td>\
             <td>Tag <a href=\"{url}/tree/{tag}\"><code>{tag}</code></a> at commit \
             <a href=\"{url}/commit/{commit}\"><code>{commit}</code></a>, installed from crates.io</td>\
             <td><a href=\"{tag}/api/index.html\">docs.rs pages of {version}</a> and \
             <a href=\"{reference}\">the complete reference</a></td></tr>",
        )
        .unwrap();
    }
    format!(
        "<!DOCTYPE html>\n\
         <html lang=\"en\">\n\
         <head>\n\
         <meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>Ryft Guide Versions</title>\n\
         <style>\n\
         :root {{ color-scheme: light dark; }}\n\
         body {{ margin: 0; font-family: system-ui, sans-serif; line-height: 1.5; }}\n\
         main {{ max-width: 56rem; margin: 0 auto; padding: 2rem 1.5rem 4rem; }}\n\
         code {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.9em; }}\n\
         td code {{ overflow-wrap: anywhere; }}\n\
         table {{ width: 100%; border-collapse: collapse; }}\n\
         th, td {{ padding: 0.4rem 0.75rem; border-bottom: 1px solid GrayText; text-align: left; }}\n\
         td {{ vertical-align: top; }}\n\
         tr:target {{ outline: 2px solid Highlight; }}\n\
         </style>\n\
         </head>\n\
         <body>\n\
         <main>\n\
         <h1>Ryft Guide Versions</h1>\n\
         <p>Each version of the guide documents the code that its dependency entries install. The development guide \
         follows <code>main</code>, and each released guide documents the packages of its release on crates.io. A \
         chapter that a version does not have leads here.</p>\n\
         <table>\n\
         <thead><tr><th>Guide</th><th>Code</th><th>API reference</th></tr></thead>\n\
         <tbody>\n{rows}</tbody>\n\
         </table>\n\
         </main>\n\
         </body>\n\
         </html>\n",
    )
}

/// Requires that [`VERSIONS_MANIFEST_FILE`] at `root`, which is deployed at `/<site_root>/`, has the current schema
/// and that every path it names exists in the site, with an entry page and each listed chapter.
fn validate_manifest(root: &Path, site_root: &str) -> Result<(), Error> {
    let path = root.join(VERSIONS_MANIFEST_FILE);
    let text = std::fs::read_to_string(&path).map_err(Error::io(&path))?;
    let manifest: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| Error::check(format!("`{VERSIONS_MANIFEST_FILE}` is not valid JSON: {error}")))?;
    if manifest["schema"] != VERSIONS_SCHEMA {
        return Err(Error::check(format!("`{VERSIONS_MANIFEST_FILE}` does not have schema {VERSIONS_SCHEMA}")));
    }
    let versions = manifest["versions"].as_array().map(Vec::as_slice).unwrap_or_default();
    let prefix = format!("/{site_root}/");
    for entry in std::iter::once(&manifest["development"]).chain(versions) {
        let book = entry["path"].as_str().unwrap_or_default();
        let Some(directory) = book.strip_prefix(&prefix).filter(|_| book.ends_with('/')) else {
            return Err(Error::check(format!(
                "`{VERSIONS_MANIFEST_FILE}` names the book `{book}`, which is not a directory under `{prefix}`",
            )));
        };
        let chapters = entry["chapters"].as_array().map(Vec::as_slice).unwrap_or_default();
        let pages = std::iter::once("index.html").chain(chapters.iter().map(|chapter| chapter.as_str().unwrap_or("")));
        for page in pages {
            let target = root.join(directory).join(page);
            if page.is_empty() || page.contains("..") || !target.is_file() {
                return Err(Error::check(format!(
                    "`{VERSIONS_MANIFEST_FILE}` lists `{book}{page}`, which the site does not have",
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::path::PathBuf;

    use pretty_assertions::assert_eq;
    use tempfile::TempDir;

    use crate::inventory::tests::message;
    use crate::tests::{COMMIT, options};

    use super::*;

    /// A digest that no test bundle has.
    const WRONG_DIGEST: &str = "0000000000000000000000000000000000000000000000000000000000000000";

    /// Returns the manifest of the release book of `version`, documented from [`COMMIT`], with two chapters.
    fn release_manifest(version: &str) -> ReleaseManifest {
        ReleaseManifest {
            version: version.to_string(),
            tag: format!("v{version}"),
            commit: COMMIT.to_string(),
            dirty: false,
            preview: false,
            toolchain: "1.2.3".to_string(),
            packages: BTreeMap::from([("ryft".to_string(), version.to_string())]),
            chapters: vec!["index.html".to_string(), "getting-started/installation.html".to_string()],
        }
    }

    /// Writes a gzip-compressed tar archive named `name` into `directory` with the given entries, each a path and the
    /// bytes of a file, or `None` for a directory. Returns its path.
    fn archive(directory: &Path, name: &str, entries: &[(&str, Option<&[u8]>)]) -> PathBuf {
        let mut builder = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default()));
        for (path, bytes) in entries {
            let mut header = tar::Header::new_gnu();
            match bytes {
                Some(bytes) => {
                    header.set_size(bytes.len() as u64);
                    header.set_mode(0o644);
                    header.set_cksum();
                    builder.append_data(&mut header, path, *bytes).unwrap();
                }
                None => {
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_size(0);
                    header.set_mode(0o755);
                    header.set_cksum();
                    builder.append_data(&mut header, path, &[][..]).unwrap();
                }
            }
        }
        let compressed = builder.into_inner().unwrap().finish().unwrap();
        let path = directory.join(name);
        std::fs::File::create(&path).unwrap().write_all(&compressed).unwrap();
        path
    }

    /// Writes the bundle of the release book that `manifest` describes into `directory` and returns its digest.
    fn bundle(directory: &Path, manifest: &ReleaseManifest) -> String {
        let tag = &manifest.tag;
        let text = serde_json::to_vec(manifest).unwrap();
        let paths = [
            format!("{tag}/"),
            format!("{tag}/index.html"),
            format!("{tag}/getting-started/installation.html"),
            format!("{tag}/{RELEASE_MANIFEST_FILE}"),
        ];
        let entries = [
            (paths[0].as_str(), None),
            (paths[1].as_str(), Some(&b"<h1>Ryft</h1>"[..])),
            (paths[2].as_str(), Some(&b""[..])),
            (paths[3].as_str(), Some(text.as_slice())),
        ];
        let path = archive(directory, &bundle_name(tag), &entries);
        sha256(&path, &options(&["build"])).unwrap()
    }

    /// Returns a development site root with the entry page and one chapter, under a fresh directory.
    fn development_site() -> (TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("ryft");
        std::fs::create_dir_all(root.join("getting-started")).unwrap();
        std::fs::write(root.join("index.html"), "<h1>Ryft</h1>").unwrap();
        std::fs::write(root.join("getting-started").join("installation.html"), "").unwrap();
        (directory, root)
    }

    /// The pages of the development book of [`development_site`].
    fn development_chapters() -> Vec<String> {
        vec!["index.html".to_string(), "getting-started/installation.html".to_string()]
    }

    /// Returns the list of versions that retains each given version and digest, in order.
    fn versions(retained: &[(&str, &str)]) -> Versions {
        let text = retained
            .iter()
            .map(|(version, digest)| format!("[[versions]]\nversion = \"{version}\"\nsha256 = \"{digest}\"\n\n"))
            .collect::<String>();
        Versions::parse(&text, "docs/versions.toml").unwrap()
    }

    #[test]
    fn test_versions_parse() {
        let text = "# Nothing is retained yet.\n";
        assert_eq!(Versions::parse(text, "docs/versions.toml").unwrap(), Versions::default());
        let retained = versions(&[("0.1.0", WRONG_DIGEST), ("0.0.4", WRONG_DIGEST), ("0.0.4-rc.1", WRONG_DIGEST)]);
        assert_eq!(retained.retained.len(), 3);
        assert!(!retained.is_empty());
        assert_eq!(retained.oldest(), Some("0.0.4-rc.1"));
        assert_eq!(Versions::default().oldest(), None);
        assert!(Versions::default().is_empty());
    }

    #[test]
    fn test_versions_parse_errors() {
        let parse = |text: &str| message(Versions::parse(text, "docs/versions.toml"));
        assert!(parse("[[versions]]\nversion = \"0.0.4\"\n").starts_with("`docs/versions.toml` is not valid"));
        assert!(
            parse(&format!("[[versions]]\nversion = \"0.0.4\"\nsha256 = \"{WRONG_DIGEST}\"\ntag = \"v0.0.4\"\n"))
                .starts_with("`docs/versions.toml` is not valid")
        );
        assert_eq!(
            parse(&format!("[[versions]]\nversion = \"v0.0.4\"\nsha256 = \"{WRONG_DIGEST}\"\n")),
            "`docs/versions.toml` lists the version `v0.0.4`, which is not of the form `<major>.<minor>.<patch>`",
        );
        assert_eq!(
            parse("[[versions]]\nversion = \"0.0.4\"\nsha256 = \"ABC\"\n"),
            "`docs/versions.toml` gives version 0.0.4 the digest `ABC`, which is not 64 lowercase hexadecimal digits",
        );
        let listed = |first: &str, second: &str| {
            format!(
                "[[versions]]\nversion = \"{first}\"\nsha256 = \"{WRONG_DIGEST}\"\n\n\
                 [[versions]]\nversion = \"{second}\"\nsha256 = \"{WRONG_DIGEST}\"\n",
            )
        };
        assert_eq!(
            parse(&listed("0.0.3", "0.0.4")),
            "`docs/versions.toml` lists version 0.0.4 after 0.0.3, and it must list each version once, newest first",
        );
        assert_eq!(
            parse(&listed("0.0.4", "0.0.4")),
            "`docs/versions.toml` lists version 0.0.4 after 0.0.4, and it must list each version once, newest first",
        );
    }

    #[test]
    fn test_versions_load() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("versions.toml");
        std::fs::write(&path, format!("[[versions]]\nversion = \"0.0.4\"\nsha256 = \"{WRONG_DIGEST}\"\n")).unwrap();
        assert_eq!(Versions::load(&path).unwrap().oldest(), Some("0.0.4"));
        assert!(Versions::load(&directory.path().join("missing.toml")).is_err());
    }

    #[test]
    fn test_bundle_name() {
        assert_eq!(bundle_name("v0.0.4"), "ryft-guide-v0.0.4.tar.gz");
    }

    #[test]
    fn test_version_key() {
        assert_eq!(version_key("0.0.4"), Some((0, 0, 4, true, "")));
        assert_eq!(version_key("1.20.3-rc.1"), Some((1, 20, 3, false, "rc.1")));
        assert!(version_key("0.0.4-rc.1") < version_key("0.0.4"));
        assert!(version_key("0.0.10") > version_key("0.0.9"));
        for invalid in ["", "0.0", "0.0.4.1", "v0.0.4", "0.0.x", "0..4", "0.0.4-", "0.0.4-rc/1", "0.0.4+build"] {
            assert_eq!(version_key(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn test_assemble() {
        let bundles = tempfile::tempdir().unwrap();
        let newer = bundle(bundles.path(), &release_manifest("0.1.0"));
        let older = bundle(bundles.path(), &release_manifest("0.0.4"));
        let (_directory, root) = development_site();
        let options =
            options(&["build", "--publish", "--versions", "v.toml", "--bundles-dir", bundles.path().to_str().unwrap()]);
        let retained = versions(&[("0.1.0", &newer), ("0.0.4", &older)]);
        let tags = assemble(&options, &root, "ryft", &retained, COMMIT, &development_chapters()).unwrap();
        assert_eq!(tags, ["v0.1.0", "v0.0.4"]);
        assert_eq!(std::fs::read_to_string(root.join("v0.0.4").join("index.html")).unwrap(), "<h1>Ryft</h1>");

        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(VERSIONS_MANIFEST_FILE)).unwrap()).unwrap();
        let chapters = development_chapters();
        assert_eq!(
            manifest,
            serde_json::json!({
                "schema": 1,
                "development": { "path": "/ryft/", "commit": COMMIT, "chapters": chapters },
                "versions": [
                    {
                        "version": "0.1.0",
                        "path": "/ryft/v0.1.0/",
                        "tag": "v0.1.0",
                        "commit": COMMIT,
                        "chapters": chapters,
                        "packages": { "ryft": "0.1.0" },
                        "reference": "https://github.com/eaplatanios/ryft/releases/download/v0.1.0/\
                                      ryft-api-reference-v0.1.0.tar.gz",
                    },
                    {
                        "version": "0.0.4",
                        "path": "/ryft/v0.0.4/",
                        "tag": "v0.0.4",
                        "commit": COMMIT,
                        "chapters": chapters,
                        "packages": { "ryft": "0.0.4" },
                        "reference": "https://github.com/eaplatanios/ryft/releases/download/v0.0.4/\
                                      ryft-api-reference-v0.0.4.tar.gz",
                    },
                ],
            }),
        );
        let index = std::fs::read_to_string(root.join(VERSIONS_INDEX_FILE)).unwrap();
        assert_eq!(index, index_page(COMMIT, &[release_manifest("0.1.0"), release_manifest("0.0.4")]));

        // Without retained versions the manifest lists only the development book, and no bundle is needed.
        let (_directory, root) = development_site();
        let options = crate::tests::options(&["build", "--versions", "v.toml"]);
        assert_eq!(assemble(&options, &root, "ryft", &Versions::default(), COMMIT, &chapters).unwrap(), [""; 0]);
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(VERSIONS_MANIFEST_FILE)).unwrap()).unwrap();
        assert_eq!(manifest["versions"], serde_json::json!([]));
        assert!(root.join(VERSIONS_INDEX_FILE).is_file());
    }

    #[test]
    fn test_assemble_errors() {
        let bundles = tempfile::tempdir().unwrap();
        let digest = bundle(bundles.path(), &release_manifest("0.0.4"));
        let directory = bundles.path().to_str().unwrap();
        let build = |arguments: &[&str], retained: &Versions| {
            let (_site, root) = development_site();
            let options = options(arguments);
            assemble(&options, &root, "ryft", retained, COMMIT, &development_chapters())
        };
        let publish = ["build", "--publish", "--versions", "v.toml", "--bundles-dir", directory];

        // A digest that differs from the recorded one fails, naming both.
        let wrong = versions(&[("0.0.4", WRONG_DIGEST)]);
        let failure = message(build(&publish, &wrong));
        assert!(failure.ends_with(&format!(
            "ryft-guide-v0.0.4.tar.gz` has the SHA-256 digest {digest}, and the list of versions records \
             {WRONG_DIGEST} for version 0.0.4",
        )));

        assert_eq!(
            message(build(&["build", "--versions", "v.toml"], &versions(&[("0.0.4", &digest)]))),
            "the list of versions retains 1 released books, so pass `--bundles-dir` with their bundles",
        );
        let missing = message(build(&publish, &versions(&[("0.0.3", &digest)])));
        assert!(missing.ends_with(
            "ryft-guide-v0.0.3.tar.gz` does not exist. Download it from the assets of the `v0.0.3` release"
        ));

        // A publication build rejects a preview, which an ordinary build only reports.
        let previews = tempfile::tempdir().unwrap();
        let preview = bundle(previews.path(), &ReleaseManifest { preview: true, ..release_manifest("0.0.4") });
        let directory = previews.path().to_str().unwrap();
        let retained = versions(&[("0.0.4", &preview)]);
        assert_eq!(
            message(build(&["build", "--publish", "--versions", "v.toml", "--bundles-dir", directory], &retained)),
            "the bundle of version 0.0.4 was built as a preview, so it must not be published. Build it with \
             `--release` from the clean tag",
        );
        assert!(build(&["build", "--api", "--versions", "v.toml", "--bundles-dir", directory], &retained).is_ok());

        // A bundle must describe the version that it is listed as.
        let renamed = tempfile::tempdir().unwrap();
        let mut other = release_manifest("0.0.4");
        other.version = "0.0.3".to_string();
        let digest = bundle(renamed.path(), &other);
        let directory = renamed.path().to_str().unwrap();
        assert_eq!(
            message(build(
                &["build", "--versions", "v.toml", "--bundles-dir", directory],
                &versions(&[("0.0.4", &digest)])
            )),
            "the bundle of version 0.0.4 describes version 0.0.3 with tag `v0.0.4`",
        );

        // A development book that already has the directory keeps it.
        let (_site, root) = development_site();
        std::fs::create_dir(root.join("v0.0.4")).unwrap();
        let retained = versions(&[("0.0.4", &bundle(bundles.path(), &release_manifest("0.0.4")))]);
        let options = options(&["build", "--versions", "v.toml", "--bundles-dir", bundles.path().to_str().unwrap()]);
        assert_eq!(
            message(assemble(&options, &root, "ryft", &retained, COMMIT, &development_chapters())),
            "the development book already has `v0.0.4`, so the released book cannot be inserted there",
        );
    }

    #[test]
    fn test_unpack_bundle() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("ryft");
        std::fs::create_dir(&root).unwrap();
        let good = archive(directory.path(), "good.tar.gz", &[("v0.0.4/", None), ("v0.0.4/index.html", Some(b"x"))]);
        unpack_bundle(&good, &root, "v0.0.4").unwrap();
        assert_eq!(std::fs::read_to_string(root.join("v0.0.4").join("index.html")).unwrap(), "x");

        for (name, path) in [("other.tar.gz", "v0.0.3/index.html"), ("top.tar.gz", "index.html")] {
            let bad = archive(directory.path(), name, &[(path, Some(b"x"))]);
            assert!(message(unpack_bundle(&bad, &root, "v0.0.4")).ends_with(&format!(
                "{name}` holds `{path}`, and a release bundle may hold only files and directories under `v0.0.4/`",
            )));
        }

        // A symbolic link could point anywhere once the bundle is extracted.
        let mut builder = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default()));
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        header.set_cksum();
        builder.append_link(&mut header, "v0.0.4/link.html", "/etc/passwd").unwrap();
        let path = directory.path().join("link.tar.gz");
        std::fs::write(&path, builder.into_inner().unwrap().finish().unwrap()).unwrap();
        assert!(message(unpack_bundle(&path, &root, "v0.0.4")).ends_with(
            "holds `v0.0.4/link.html`, and a release \
             bundle may hold only files and directories under `v0.0.4/`"
        ));
    }

    #[test]
    fn test_index_page() {
        let page = index_page(COMMIT, &[release_manifest("0.0.4")]);
        assert!(page.contains(
            "<tr id=\"development\"><td><a href=\"index.html\">Development</a></td><td>Commit \
             <a href=\"https://github.com/eaplatanios/ryft/commit/0123456789abcdef0123456789abcdef01234567\">",
        ));
        assert!(page.contains(
            "<tr id=\"v0.0.4\"><td><a href=\"v0.0.4/index.html\">Ryft 0.0.4</a></td><td>Tag \
             <a href=\"https://github.com/eaplatanios/ryft/tree/v0.0.4\"><code>v0.0.4</code></a> at commit ",
        ));
        assert!(page.contains(
            "<a href=\"https://github.com/eaplatanios/ryft/releases/download/v0.0.4/ryft-api-reference-v0.0.4.tar.gz\">\
             the complete reference</a>",
        ));
        let page = crate::html::Page::parse(&page);
        assert_eq!(page.identifiers().len(), 2);
        assert!(page.identifiers().contains("development") && page.identifiers().contains("v0.0.4"));
    }

    #[test]
    fn test_validate_manifest() {
        let (_directory, root) = development_site();
        let write = |value: serde_json::Value| write_json(&root.join(VERSIONS_MANIFEST_FILE), &value).unwrap();
        let development = serde_json::json!({ "path": "/ryft/", "commit": COMMIT, "chapters": development_chapters() });
        write(serde_json::json!({ "schema": 1, "development": development, "versions": [] }));
        validate_manifest(&root, "ryft").unwrap();

        write(serde_json::json!({ "schema": 2, "development": development, "versions": [] }));
        assert_eq!(message(validate_manifest(&root, "ryft")), "`versions.json` does not have schema 1");
        let missing = serde_json::json!({ "path": "/ryft/v0.0.4/", "chapters": ["index.html"] });
        write(serde_json::json!({ "schema": 1, "development": development, "versions": [missing] }));
        assert_eq!(
            message(validate_manifest(&root, "ryft")),
            "`versions.json` lists `/ryft/v0.0.4/index.html`, which the site does not have",
        );
        let chapter = serde_json::json!({ "path": "/ryft/", "chapters": ["later.html"] });
        write(serde_json::json!({ "schema": 1, "development": chapter, "versions": [] }));
        assert_eq!(
            message(validate_manifest(&root, "ryft")),
            "`versions.json` lists `/ryft/later.html`, which the site does not have",
        );
        let outside = serde_json::json!({ "path": "/other/", "chapters": [] });
        write(serde_json::json!({ "schema": 1, "development": outside, "versions": [] }));
        assert_eq!(
            message(validate_manifest(&root, "ryft")),
            "`versions.json` names the book `/other/`, which is not a directory under `/ryft/`",
        );
    }
}
