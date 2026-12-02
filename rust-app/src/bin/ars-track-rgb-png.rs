use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use ars_track::rgb_png::encode_png;
use image::RgbImage;
use png::{BitDepth, ColorType, Decoder};
use serde::Deserialize;

#[derive(Deserialize)]
struct Request {
    size: [u32; 2],
    destination: PathBuf,
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
struct Frame {
    index: usize,
    path: PathBuf,
}

fn read_plate(path: &Path, size: [u32; 2]) -> Option<RgbImage> {
    let mut decoder = Decoder::new(BufReader::new(File::open(path).ok()?));
    decoder.set_ignore_text_chunk(true);
    let mut reader = decoder.read_info().ok()?;
    let info = reader.info();
    if info.color_type != ColorType::Rgb
        || info.bit_depth != BitDepth::Eight
        || info.size() != (size[0], size[1])
        || info.animation_control.is_some()
        || info.exif_metadata.is_some()
        || info.trns.is_some()
    {
        return None;
    }
    let length = reader.output_buffer_size()?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(length).ok()?;
    pixels.resize(length, 0);
    reader.next_frame(&mut pixels).ok()?;
    reader.finish().ok()?;
    // Older PNGs can store orientation metadata after the image data.
    if reader.info().exif_metadata.is_some() {
        return None;
    }
    RgbImage::from_raw(size[0], size[1], pixels)
}

fn run() -> Result<bool> {
    let request_path = std::env::args_os().nth(1).context("Expected a request path")?;
    let request: Request = serde_json::from_reader(BufReader::new(File::open(request_path)?))?;
    fs::create_dir(&request.destination)?;
    let pending = request.destination.join("frame.tmp");
    for frame in request.frames {
        let Some(pixels) = read_plate(&frame.path, request.size) else {
            return Ok(false);
        };
        let path = request.destination.join(format!("{:06}.png", frame.index));
        {
            let mut file = File::create_new(&pending)?;
            encode_png(&mut file, &pixels)
                .with_context(|| format!("PNG frame {}", frame.index + 1))?;
        }
        fs::rename(&pending, &path)?;
    }
    Ok(true)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
