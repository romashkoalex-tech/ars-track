use std::fs::File;
use std::io::{BufWriter, Write};

use anyhow::Result;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ImageEncoder, RgbImage};

pub fn encode_png(file: &mut File, pixels: &RgbImage) -> Result<()> {
    let mut writer = BufWriter::new(file);
    PngEncoder::new_with_quality(&mut writer, CompressionType::Fast, FilterType::Adaptive)
        .write_image(
            pixels.as_raw(),
            pixels.width(),
            pixels.height(),
            image::ExtendedColorType::Rgb8,
        )?;
    writer.flush()?;
    Ok(())
}
