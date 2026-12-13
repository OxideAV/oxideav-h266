# oxideav-h266

[![CI](https://github.com/OxideAV/oxideav-h266/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-h266/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-h266.svg)](https://crates.io/crates/oxideav-h266) [![docs.rs](https://docs.rs/oxideav-h266/badge.svg)](https://docs.rs/oxideav-h266) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust **H.266 / VVC** (ITU-T H.266 | ISO/IEC 23090-3) codec for
oxideav. Zero C dependencies, no FFI, no `*-sys` crates.

VVC is a very large specification (500+ pages); this crate is a
spec-driven implementation. It provides a complete NAL framing +
parameter-set parsing layer, a decoder that reconstructs every staged
JVET conformance stream byte-exactly (the intra tools and the full
inter tool chain — affine merge + non-merge, SbTMVP, GPM, MMVD, CIIP,
SMVD, AMVR incl. the affine arm, BCW, BDOF, PROF, DMVR), a stills
(all-intra) encoder for any geometry and chroma format at 8 – 10 bits,
lossy and lossless, with matrix-based intra prediction, intra
sub-partitions and BDPCM in its decision, and — since r477 — a real
framework face for both: the registry decoder streams Annex B or
`vvcC`-framed packets in output order, the registry encoder declares
its layouts and hands containers a `VvcDecoderConfigurationRecord`.
The SPS VUI and the SEI messages of Rec. ITU-T H.274 are parsed and
written: the colour description is stated on the stream parameters,
the decoded picture hash checks every picture. Since r490 the encoder
also codes video: IDR pictures followed by P pictures (skip / merge /
explicit motion vectors, quarter-sample motion search, temporal motion
vector prediction, an adaptive loop filter decision, an effort ladder)
in the same conforming stream. B pictures, intra CUs inside
P pictures and multilayer decoding are not built yet.

Part of the [oxideav](https://github.com/OxideAV/oxideav-workspace)
framework but usable standalone.

[Engineering notes](ENGINEERING.md) cover decoder and encoder options, VUI and SEI, conformance and performance.

The registry accepts Annex B or a `vvcC` record in the codec parameters. For inter encoding, set `keyint` above one. P pictures require lossy coding, one tile and one slice, with wavefront processing and palette coding disabled.

## Installation

```toml
[dependencies]
oxideav-core = "0.1"
oxideav-h266 = "0.0.12"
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
