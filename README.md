# oxideav-h266

[![CI](https://github.com/OxideAV/oxideav-h266/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-h266/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-h266.svg)](https://crates.io/crates/oxideav-h266) [![docs.rs](https://docs.rs/oxideav-h266/badge.svg)](https://docs.rs/oxideav-h266) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust **H.266 / VVC** (ITU-T H.266 | ISO/IEC 23090-3) codec for
oxideav. Zero C dependencies, no FFI, no `*-sys` crates.

The registry decoder accepts Annex B or `vvcC` packets and returns pictures
in output order. Both decoder paths match all **112 staged JVET streams**
byte for byte, including the 12-bit and 16-bit range extensions, adaptive
colour transform, reference picture resampling and inter-layer prediction.

`register` also installs an Annex B reader and writer for `.vvc`, `.h266`
and `.266`. The reader buffers one coded picture (limit 256 MiB) plus
lookahead. It reports the first SPS dimensions and assigns decode-order
timestamps. Display timestamps come from the decoder. Raw files have no
index or declared duration. The writer accepts Annex B packets or
length-prefixed samples with a `vvcC` configuration record.

For multilayer streams, set `output_layer_set` in the registry options or
call `StreamDecoder::set_output_layer_set` to override the OPI or VPS
default. The direct decoder reports `layer_id` and `output_flag` on each
decoded picture.

The encoder supports still images and IDR + P sequences, 8-bit and 10-bit
samples and all four chroma formats. It writes configuration records, colour
metadata and decoded picture hashes. Inter coding uses quarter-sample search,
temporal prediction and adaptive loop filtering. B-picture encoding and
intra blocks within P pictures remain unsupported.

Part of the [oxideav](https://github.com/OxideAV/oxideav-workspace)
framework but usable standalone.

[Engineering notes](ENGINEERING.md) cover decoder and encoder options, VUI and SEI, conformance and performance.

For inter encoding, set `keyint` above one. P pictures require lossy coding, one tile and one slice, with wavefront processing and palette coding disabled.

## Installation

```toml
[dependencies]
oxideav-core = "0.3"
oxideav-h266 = "0.0.15"
```

## Usage

Registering the codec wires the decoder and the encoder into
`oxideav`'s codec registry:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_core::CodecRegistry;
    let mut codecs = CodecRegistry::new();
    oxideav_h266::register_codecs(&mut codecs);
    Ok(())
}
```

Or, via the unified `RuntimeContext` entry point:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = oxideav_core::RuntimeContext::new();
    oxideav_h266::register(&mut ctx);
    Ok(())
}
```

Decoding packets through the registry (Annex B here; a `vvcC` record
goes in `params.extradata`):

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_core::{CodecId, CodecParameters, Error, Frame, Packet, TimeBase};
    let mut ctx = oxideav_core::RuntimeContext::new();
    oxideav_h266::register(&mut ctx);
    let annex_b = std::fs::read("input.vvc")?;
    let params = CodecParameters::video(CodecId::new("h266"));
    let mut dec = ctx.codecs.first_decoder(&params)?;
    for (i, au) in oxideav_h266::decoder::split_access_units(&annex_b).iter().enumerate() {
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 25), au.to_vec()).with_pts(i as i64))?;
        while let Ok(Frame::Video(frame)) = dec.receive_frame() {
            // frame.pts, frame.image_planes(); dec.output_pixel_format() labels them
        }
    }
    dec.flush()?;
    Ok(())
}
```

Encoding through the registry (`vvcc` framing, quality 80):

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_core::{CodecId, CodecOptions, CodecParameters, PixelFormat, Rational};
    let mut ctx = oxideav_core::RuntimeContext::new();
    oxideav_h266::register(&mut ctx);
    let mut params = CodecParameters::video(CodecId::new("h266"));
    params.width = Some(640);
    params.height = Some(480);
    params.pixel_format = Some(PixelFormat::Yuv420P);
    params.frame_rate = Some(Rational::new(30, 1));
    params.options = CodecOptions::new().set("format", "vvcc").set("quality", "80");
    let mut enc = ctx.codecs.first_encoder(&params)?;
    // enc.output_params().extradata is the VvcDecoderConfigurationRecord;
    // enc.send_frame(&frame)?; enc.receive_packet()? gives one sample per frame.
    Ok(())
}
```

Parsing parameter sets directly without going through the registry:

```rust
fn main() -> Result<(), oxideav_core::Error> {
    use oxideav_h266::nal::{iter_annex_b, extract_rbsp, NalUnitType};
    use oxideav_h266::sps::parse_sps;

    let stream: Vec<u8> = Vec::new();
    let bytes: &[u8] = &stream; // Annex B stream
    for nal in iter_annex_b(bytes) {
        if nal.header.nal_unit_type == NalUnitType::SpsNut {
            let rbsp = extract_rbsp(nal.payload());
            let sps = parse_sps(&rbsp)?;
            println!(
                "{}x{} {}-bit",
                sps.cropped_width(),
                sps.cropped_height(),
                sps.bit_depth_y(),
            );
        }
    }
    Ok(())
}
```

## Spec reference

Parser code references ITU-T H.266 | ISO/IEC 23090-3 (2026-01 edition)
section numbers in the comments. No third-party decoder sources were
consulted — the implementation is spec-only.

## License

MIT — see [LICENSE](LICENSE).
