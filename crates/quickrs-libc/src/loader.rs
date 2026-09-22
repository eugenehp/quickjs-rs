//! A module loader backed by the file system.

use quickrs_core::module::ModuleLoader;
use std::path::{Path, PathBuf};

/// Resolves specifiers relative to the importing file and reads them from disk.
pub struct FileLoader {
    /// Directory that a bare or relative specifier at the top level is resolved
    /// against.
    pub base: PathBuf,
}

impl FileLoader {
    pub fn new(base: impl AsRef<Path>) -> FileLoader {
        FileLoader {
            base: base.as_ref().to_path_buf(),
        }
    }
}

impl ModuleLoader for FileLoader {
    fn resolve(&mut self, importer: &str, specifier: &str) -> Result<String, String> {
        // A `qjs:` specifier names a module the engine provides rather than a
        // file, and is passed through untouched.
        if specifier.starts_with("qjs:") {
            return Ok(specifier.to_string());
        }
        // An absolute specifier is taken as is; a relative one is resolved
        // against the importing file's directory, matching how Node and the
        // browsers treat `./` and `../`.
        let path = Path::new(specifier);
        if path.is_absolute() {
            return Ok(specifier.to_string());
        }
        let dir = Path::new(importer)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| self.base.clone());
        let joined = dir.join(specifier);
        // Normalise `.` and `..` without touching the file system, so that two
        // spellings of one module resolve to the same key. A leading `..` has
        // nothing to pop and has to be kept, or a relative base like
        // `../quickjs/tests` would collapse to `quickjs/tests`.
        let mut parts: Vec<std::ffi::OsString> = Vec::new();
        for c in joined.components() {
            use std::path::Component::*;
            match c {
                CurDir => {}
                ParentDir => {
                    let can_pop = parts
                        .last()
                        .is_some_and(|p| p.as_os_str() != std::ffi::OsStr::new(".."));
                    if can_pop {
                        parts.pop();
                    } else {
                        parts.push("..".into());
                    }
                }
                other => parts.push(other.as_os_str().to_os_string()),
            }
        }
        let mut out = PathBuf::new();
        for p in parts {
            out.push(p);
        }
        Ok(out.to_string_lossy().into_owned())
    }

    fn load(&mut self, specifier: &str) -> Result<String, String> {
        super::read_file(specifier).map_err(|e| format!("cannot load '{specifier}': {e}"))
    }
}
