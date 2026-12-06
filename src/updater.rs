//! In-plugin update check against the GitHub Releases of this repository.
//!
//! Flow: check (background thread) -> user clicks "Atualizar" -> download the
//! release zip -> rename the installed .clap to .clap.old (Windows allows
//! renaming a loaded DLL but not overwriting it) -> copy the new .clap in
//! place -> the user restarts the DAW to load it.
//!
//! No signature is verified yet: the zip is trusted because it is served by
//! GitHub over HTTPS for this repository.

use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const REPO_API: &str = "https://api.github.com/repos/subsoloundergroundx-sudo/comp-dynamics-eq/releases/latest";
const ASSET_NAME: &str = "Comp-Dynamics-EQ-windows.zip";
const CLAP_NAME: &str = "Comp Dynamics EQ.clap";
const INSTALL_DIR: &str = r"C:\Program Files\Common Files\CLAP";

/// Build number injected by CI (`CDEQ_BUILD` = GitHub run number). Local builds use 0.
pub const BUILD_NUMBER: u64 = match option_env!("CDEQ_BUILD") {
    Some(s) => parse_u64(s),
    None => 0,
};

const fn parse_u64(s: &str) -> u64 {
    let b = s.as_bytes();
    let mut i = 0;
    let mut v = 0u64;
    while i < b.len() {
        let c = b[i];
        if c >= b'0' && c <= b'9' {
            v = v * 10 + (c - b'0') as u64;
        }
        i += 1;
    }
    v
}

#[derive(Clone, Debug, PartialEq)]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate,
    Available { build: u64, url: String },
    Downloading,
    Ready,
    Error(String),
}

pub type SharedState = Arc<Mutex<UpdateState>>;

pub fn new_state() -> SharedState {
    Arc::new(Mutex::new(UpdateState::Idle))
}

fn set(state: &SharedState, s: UpdateState) {
    if let Ok(mut g) = state.lock() {
        *g = s;
    }
}

/// Path of the installed .clap that the host loads.
pub fn installed_clap() -> PathBuf {
    Path::new(INSTALL_DIR).join(CLAP_NAME)
}

/// Remove a leftover .old from a previous update. Call once at plugin start.
pub fn cleanup_old() {
    let _ = fs::remove_file(installed_clap().with_extension("clap.old"));
}

/// Start a background check. Never blocks the caller or the audio thread.
pub fn check_in_background(state: SharedState) {
    set(&state, UpdateState::Checking);
    std::thread::spawn(move || match fetch_latest() {
        Ok(Some((build, url))) if build > BUILD_NUMBER => {
            set(&state, UpdateState::Available { build, url })
        }
        Ok(_) => set(&state, UpdateState::UpToDate),
        Err(e) => set(&state, UpdateState::Error(e)),
    });
}

fn fetch_latest() -> Result<Option<(u64, String)>, String> {
    let body: String = ureq::get(REPO_API)
        .set("User-Agent", "comp-dynamics-eq")
        .set("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("sem conexão: {e}"))?
        .into_string()
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let tag = json["tag_name"].as_str().unwrap_or("");
    let build = match tag.strip_prefix("build-").and_then(|n| n.parse::<u64>().ok()) {
        Some(b) => b,
        None => return Ok(None),
    };
    let url = json["assets"]
        .as_array()
        .and_then(|a| a.iter().find(|x| x["name"] == ASSET_NAME))
        .and_then(|x| x["browser_download_url"].as_str())
        .map(str::to_owned);
    Ok(url.map(|u| (build, u)))
}

/// Download the release and swap it in. Runs on a background thread.
pub fn install_in_background(state: SharedState, url: String) {
    set(&state, UpdateState::Downloading);
    std::thread::spawn(move || match download_and_swap(&url) {
        Ok(()) => set(&state, UpdateState::Ready),
        Err(e) => set(&state, UpdateState::Error(e)),
    });
}

fn download_and_swap(url: &str) -> Result<(), String> {
    let mut bytes = Vec::new();
    ureq::get(url)
        .set("User-Agent", "comp-dynamics-eq")
        .call()
        .map_err(|e| format!("falha no download: {e}"))?
        .into_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;

    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let mut entry = zip
        .by_name(CLAP_NAME)
        .map_err(|_| "o zip não contém o .clap esperado".to_string())?;
    let mut clap = Vec::new();
    entry.read_to_end(&mut clap).map_err(|e| e.to_string())?;
    if clap.len() < 1024 {
        return Err("arquivo baixado parece corrompido".into());
    }

    let target = installed_clap();
    let old = target.with_extension("clap.old");
    let staged = target.with_extension("clap.new");
    fs::write(&staged, &clap).map_err(|e| format!("sem permissão para escrever ({e}); execute a DAW como administrador na primeira atualização"))?;
    let _ = fs::remove_file(&old);
    // Renaming a loaded DLL is allowed on Windows; overwriting it is not.
    if target.exists() {
        fs::rename(&target, &old).map_err(|e| format!("não consegui mover o plugin atual: {e}"))?;
    }
    fs::rename(&staged, &target).map_err(|e| format!("não consegui instalar a versão nova: {e}"))?;
    Ok(())
}
