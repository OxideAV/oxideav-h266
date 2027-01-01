//! Raw Annex B video. Keep only the current coded picture and a short
//! lookahead. Parameter sets remain in band and the decoder derives PTS
//! from picture order, including when frames are reordered.

use crate::CODEC_ID_STR;
use crate::decoder::{output_pixel_format_for, starts_access_unit, starts_with_start_code};
use crate::nal::iter_length_prefixed;
use crate::nal::{NalHeader, NalUnitType, extract_rbsp, find_start_code, iter_annex_b};
use crate::sps::{SeqParameterSet, parse_sps};
use crate::vvcc::VvcDecoderConfigurationRecord;
use oxideav_core::{
    CodecId, CodecParameters, CodecResolver, ContainerRegistry, Demuxer, Error, Packet, ProbeData,
    ProbeScore, Rational, ReadSeek, Result, StreamInfo, TimeBase,
};
use oxideav_core::{Muxer, SharedPacket, WriteSeek};
use std::io::Write;
use std::io::{ErrorKind, Read};

const EXTENSIONS: &[&str] = &["266", "h266", "vvc"];
const CHUNK: usize = 32 * 1024;
const MAX_UNIT: usize = 256 * 1024 * 1024;

pub(super) fn register(reg: &mut ContainerRegistry) {
    reg.register_demuxer(CODEC_ID_STR, open);
    reg.register_probe(CODEC_ID_STR, probe);
    reg.register_muxer(CODEC_ID_STR, open_muxer);
    for ext in EXTENSIONS {
        reg.register_extension(ext, CODEC_ID_STR);
    }
}

fn first_sps(data: &[u8]) -> Option<SeqParameterSet> {
    let nal = iter_annex_b(data).find(|n| n.header.nal_unit_type == NalUnitType::SpsNut)?;
    parse_sps(&extract_rbsp(nal.payload())).ok()
}

fn probe(p: &ProbeData) -> ProbeScore {
    // Start codes alone also match AVC, HEVC and MPEG systems.
    if !starts_with_start_code(p.buf) || first_sps(p.buf).is_none() {
        return 0;
    }
    if p.ext.is_some_and(|ext| EXTENSIONS.contains(&ext)) {
        75
    } else {
        50
    }
}

struct Unit {
    data: Vec<u8>,
    keyframe: bool,
}

struct Reader {
    input: Box<dyn ReadSeek>,
    buf: Vec<u8>,
    start: usize,
    eof: bool,
}

impl Reader {
    fn new(input: Box<dyn ReadSeek>) -> Self {
        Self {
            input,
            buf: Vec::new(),
            start: 0,
            eof: false,
        }
    }

    fn fill(&mut self) -> Result<()> {
        let mut bytes = [0; CHUNK];
        let n = loop {
            match self.input.read(&mut bytes) {
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                r => break r?,
            }
        };
        self.eof = n == 0;
        self.buf.extend_from_slice(&bytes[..n]);
        Ok(())
    }

    fn take(&mut self, end: usize, keyframe: bool) -> Result<Unit> {
        if end - self.start > MAX_UNIT {
            return Err(Error::resource_exhausted("h266: access unit over 256 MiB"));
        }
        // Avoid shifting the remainder for every small access unit.
        let data = if self.start == 0 && end >= CHUNK {
            let rest = self.buf.split_off(end);
            std::mem::replace(&mut self.buf, rest)
        } else {
            let data = self.buf[self.start..end].to_vec();
            self.start = end;
            data
        };
        Ok(Unit { data, keyframe })
    }

    fn next(&mut self) -> Result<Unit> {
        if self.start >= CHUNK {
            self.buf.drain(..self.start);
            self.start = 0;
        }
        let mut cursor = self.start;
        let mut seen_vcl = false;
        let mut keyframe = false;
        let mut first = true;
        loop {
            if cursor - self.start > MAX_UNIT {
                return Err(Error::resource_exhausted("h266: access unit over 256 MiB"));
            }
            let Some((offset, len)) = find_start_code(&self.buf, cursor) else {
                if self.eof {
                    return if seen_vcl {
                        self.take(self.buf.len(), keyframe)
                    } else if self.start == self.buf.len() {
                        Err(Error::Eof)
                    } else {
                        Err(Error::invalid("h266: no coded picture in access unit"))
                    };
                }
                // A three- or four-byte prefix can straddle a read.
                cursor = cursor.max(self.buf.len().saturating_sub(3));
                self.fill()?;
                continue;
            };
            let body = offset + len;
            // Header and first slice bit suffice even for a very large NAL.
            while self.buf.len() < body + 3 && !self.eof {
                self.fill()?;
            }
            let ty = NalHeader::parse(&self.buf[body..])?.nal_unit_type;
            let prefix = body - len.min(4);
            if first {
                if self.buf[self.start..prefix].iter().any(|&b| b != 0) {
                    return Err(Error::invalid("h266: bytes before first start code"));
                }
                self.start = prefix;
                first = false;
            }
            let payload = &self.buf[body + 2..];
            if seen_vcl && starts_access_unit(ty, payload) {
                return self.take(prefix, keyframe);
            }
            if ty.is_vcl() {
                if payload.is_empty() {
                    return Err(Error::invalid("h266: empty slice"));
                }
                if !seen_vcl {
                    keyframe = matches!(
                        ty,
                        NalUnitType::IdrWRadl | NalUnitType::IdrNLp | NalUnitType::CraNut
                    );
                }
                seen_vcl = true;
            }
            cursor = body + 2;
        }
    }
}

fn open(input: Box<dyn ReadSeek>, _: &dyn CodecResolver) -> Result<Box<dyn Demuxer>> {
    let mut reader = Reader::new(input);
    let unit = reader.next().map_err(|e| {
        if e.is_eof() {
            Error::invalid("h266: empty byte stream")
        } else {
            e
        }
    })?;
    let sps = first_sps(&unit.data)
        .ok_or_else(|| Error::invalid("h266: no initial sequence parameter set"))?;
    let mut params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
    params.width = Some(sps.cropped_width());
    params.height = Some(sps.cropped_height());
    params.pixel_format =
        output_pixel_format_for(sps.sps_chroma_format_idc, sps.bit_depth_y()).ok();
    if let Some(vui) = sps.vui {
        params.color_signal = vui.color_signal();
    }
    // Match the registry decoder's POC clock. A raw stream without
    // timing has no known frame rate.
    let time_base = if let Some(t) = sps.general_timing_hrd
        && t.time_scale > 0
        && t.num_units_in_tick > 0
    {
        let rate = Rational::new(i64::from(t.time_scale), i64::from(t.num_units_in_tick));
        params.frame_rate = Some(rate);
        TimeBase::new(rate.den, rate.num)
    } else {
        TimeBase::new(1, 1)
    };
    let streams = [StreamInfo {
        index: 0,
        time_base,
        duration: None,
        start_time: None,
        params,
    }];
    Ok(Box::new(RawVvc {
        streams,
        reader,
        first: Some(unit),
        dts: 0,
    }))
}

struct RawVvc {
    streams: [StreamInfo; 1],
    reader: Reader,
    first: Option<Unit>,
    dts: i64,
}

impl Demuxer for RawVvc {
    fn format_name(&self) -> &str {
        CODEC_ID_STR
    }
    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }
    fn next_packet(&mut self) -> Result<Packet> {
        let unit = match self.first.take() {
            Some(u) => u,
            None => self.reader.next()?,
        };
        let mut packet =
            Packet::new(0, self.streams[0].time_base, unit.data).with_keyframe(unit.keyframe);
        packet.dts = Some(self.dts);
        packet.duration = Some(1);
        self.dts += 1;
        Ok(packet)
    }
}

fn open_muxer(output: Box<dyn WriteSeek>, streams: &[StreamInfo]) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Writer::new(output, streams)?))
}

struct Writer<W> {
    output: W,
    stream_index: u32,
    header: Vec<u8>,
    length_size: Option<u8>,
}

const START_CODE: [u8; 4] = [0, 0, 0, 1];

impl<W: Write> Writer<W> {
    fn new(output: W, streams: &[StreamInfo]) -> Result<Self> {
        let [s] = streams else {
            return Err(Error::unsupported("h266: expected a single video stream"));
        };
        if s.params.media_type != oxideav_core::MediaType::Video
            || !matches!(s.params.codec_id.as_str(), "h266" | "vvc")
        {
            return Err(Error::unsupported("h266: expected VVC video"));
        }
        let mut header = Vec::new();
        let mut length_size = None;
        let config = &s.params.extradata;
        if starts_with_start_code(config) {
            header.extend_from_slice(config);
        } else if !config.is_empty() {
            let record = VvcDecoderConfigurationRecord::parse(config)?;
            length_size = Some(record.length_size());
            for nal in record.nal_units() {
                header.extend_from_slice(&START_CODE);
                header.extend_from_slice(nal);
            }
        }
        Ok(Self {
            output,
            stream_index: s.index,
            header,
            length_size,
        })
    }

    fn write_data(&mut self, index: u32, data: &[u8]) -> Result<()> {
        if index != self.stream_index {
            return Err(Error::invalid("h266: unexpected stream index"));
        }
        if data.is_empty() {
            return Err(Error::invalid("h266: empty packet"));
        }
        // With an explicit record the length is authoritative, even
        // when a four-byte size happens to look like a start code.
        if self.length_size.is_none() && starts_with_start_code(data) {
            self.output.write_all(data)?;
        } else {
            for nal in iter_length_prefixed(data, self.length_size.unwrap_or(4))? {
                self.output.write_all(&START_CODE)?;
                self.output.write_all(nal.raw)?;
            }
        }
        Ok(())
    }
}

impl<W: Write + Send> Muxer for Writer<W> {
    fn format_name(&self) -> &str {
        CODEC_ID_STR
    }
    fn write_header(&mut self) -> Result<()> {
        self.output.write_all(&self.header)?;
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        self.write_data(p.stream_index, &p.data)
    }
    fn write_shared_packet(&mut self, p: SharedPacket) -> Result<()> {
        self.write_data(p.stream_index, p.data.as_slice())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.output.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Seek, SeekFrom};

    struct Short {
        bytes: Cursor<Vec<u8>>,
        step: usize,
        interrupt: bool,
    }
    impl Seek for Short {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.bytes.seek(pos)
        }
    }
    impl Read for Short {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            if std::mem::take(&mut self.interrupt) {
                return Err(ErrorKind::Interrupted.into());
            }
            let n = b.len().min(self.step);
            self.bytes.read(&mut b[..n])
        }
    }

    fn picture() -> Vec<u8> {
        let src = crate::reconstruct::PictureBuffer::with_chroma_format_bd(64, 48, 1, 128, 8);
        crate::encoder_pipeline::encode_idr_with_residuals_cfg(
            &src,
            28,
            crate::encoder::EncoderConfig::new(64, 48),
        )
        .unwrap()
        .0
    }

    #[test]
    fn probe_and_decode_order() {
        let mut ctx = oxideav_core::RuntimeContext::new();
        crate::register(&mut ctx);
        let one = picture();
        let mut input = Cursor::new(one.repeat(3));
        for ext in EXTENSIONS {
            assert_eq!(
                ctx.containers.container_for_extension(ext),
                Some(CODEC_ID_STR)
            );
            assert_eq!(
                ctx.containers.probe_input(&mut input, Some(ext)).unwrap(),
                CODEC_ID_STR
            );
        }
        assert_eq!(
            ctx.containers.probe_input(&mut input, None).unwrap(),
            CODEC_ID_STR
        );
        let mut d = ctx
            .containers
            .open_demuxer(CODEC_ID_STR, Box::new(input), &ctx.codecs)
            .unwrap();
        assert_eq!(d.format_name(), "h266");
        let s = &d.streams()[0];
        assert_eq!(s.params.width, Some(64));
        assert_eq!(s.params.height, Some(48));
        assert_eq!(
            s.params.pixel_format,
            Some(oxideav_core::PixelFormat::Yuv420P)
        );
        assert_eq!(s.duration, None);
        for i in 0..3 {
            let p = d.next_packet().unwrap();
            assert_eq!(p.data, one);
            assert!(p.is_keyframe());
            assert_eq!((p.pts, p.dts, p.duration), (None, Some(i), Some(1)));
        }
        for _ in 0..2 {
            assert!(d.next_packet().unwrap_err().is_eof());
        }
    }

    #[test]
    fn split_at_every_byte_of_prefix_and_header() {
        // Two slices with a separate PH, suffix SEI, then a slice
        // carrying its own picture header and an end of sequence.
        let a = [
            0,
            0,
            0,
            1,
            0,
            19 << 3 | 1,
            128,
            0,
            0,
            1,
            0,
            7 << 3 | 1,
            64,
            0,
            0,
            0,
            1,
            0,
            7 << 3 | 1,
            64,
            0,
            0,
            1,
            0,
            24 << 3 | 1,
            128,
        ];
        let b = [0, 0, 1, 0, 1, 128, 0, 0, 1, 0, 21 << 3 | 1, 128];
        let data = [a.as_slice(), b.as_slice(), a.as_slice()].concat();
        for step in 1..=data.len() {
            let mut input = Reader::new(Box::new(Short {
                bytes: Cursor::new(data.clone()),
                step,
                interrupt: true,
            }));
            for (expected, keyframe) in [(&a[..], true), (&b[..], false), (&a[..], true)] {
                let packet = input.next().unwrap();
                assert_eq!(packet.data, expected, "step {step}");
                assert_eq!(packet.keyframe, keyframe);
            }
            assert!(matches!(input.next(), Err(Error::Eof)));
        }
    }

    #[test]
    fn read_ahead_is_bounded_for_small_and_large_pictures() {
        let small = [0, 0, 0, 1, 0, 1, 128];
        let mut large = small.to_vec();
        large.resize(2 * CHUNK + 3, 9);
        let mut data = large.clone();
        data.extend(small.repeat(9000));
        data.extend_from_slice(&large);
        let mut r = Reader::new(Box::new(Cursor::new(data)));
        assert_eq!(r.next().unwrap().data, large);
        assert!(r.buf.len() <= CHUNK);
        for _ in 0..9000 {
            assert_eq!(r.next().unwrap().data, small);
        }
        assert_eq!(r.next().unwrap().data, large);
        assert!(matches!(r.next(), Err(Error::Eof)));
    }

    #[test]
    fn require_initial_parameter_set_and_picture() {
        for data in [
            &[][..],
            &[1, 2, 3],
            &[0, 0, 1, 0],
            &[0, 0, 1, 0, 1],
            &[0, 0, 1, 0, 1, 128],
            &[0, 0, 1, 0, 121, 128],
            &[0, 0, 1, 0x67, 66, 1],
            &[1, 0, 0, 1, 0, 1, 128],
        ] {
            assert_eq!(
                probe(&ProbeData {
                    buf: data,
                    ext: Some("vvc")
                }),
                0
            );
            assert!(
                open(
                    Box::new(Cursor::new(data.to_vec())),
                    &oxideav_core::NullCodecResolver
                )
                .is_err()
            );
        }
    }

    fn stream() -> StreamInfo {
        StreamInfo {
            index: 3,
            time_base: TimeBase::new(1, 25),
            duration: None,
            start_time: None,
            params: CodecParameters::video(CodecId::new("h266")),
        }
    }

    #[test]
    fn mux_raw_and_length_prefixed_pictures() {
        use crate::vvcc::annex_b_to_length_prefixed;
        let picture = picture();
        let mut stream = stream();
        let mut raw = Writer::new(Vec::new(), std::slice::from_ref(&stream)).unwrap();
        raw.write_header().unwrap();
        raw.write_packet(&Packet::new(3, stream.time_base, picture.clone()))
            .unwrap();
        raw.write_trailer().unwrap();
        assert_eq!(raw.output, picture);
        for n in [1, 2, 4] {
            stream.params.extradata = VvcDecoderConfigurationRecord::from_annex_b(&picture)
                .unwrap()
                .with_length_size(n)
                .unwrap()
                .to_bytes()
                .unwrap();
            let sample = annex_b_to_length_prefixed(&picture, n, true).unwrap();
            let mut mux = Writer::new(Vec::new(), std::slice::from_ref(&stream)).unwrap();
            assert_eq!(mux.format_name(), "h266");
            mux.write_header().unwrap();
            mux.write_shared_packet(SharedPacket::new(3, stream.time_base, sample))
                .unwrap();
            mux.write_trailer().unwrap();
            let nals = |data: &[u8]| {
                iter_annex_b(data)
                    .map(|n| n.raw.to_vec())
                    .collect::<Vec<_>>()
            };
            assert_eq!(nals(&mux.output), nals(&picture));
        }
    }

    #[test]
    fn mux_checks_stream_and_length_before_writing() {
        let mut s = stream();
        assert!(Writer::new(Vec::new(), &[]).is_err());
        s.params.codec_id = CodecId::new("vp9");
        assert!(Writer::new(Vec::new(), &[s]).is_err());
        let mut mux = Writer::new(Vec::new(), &[stream()]).unwrap();
        assert!(mux.write_data(0, &[0, 0, 1, 0, 1, 128]).is_err());
        assert!(mux.write_data(3, &[]).is_err());
        assert!(
            mux.write_data(3, &[0, 0, 0, 3, 0, 1, 128, 0, 0, 0, 3, 0])
                .is_err()
        );
        assert!(mux.output.is_empty());
        mux.write_data(3, &[0, 0, 0, 3, 0, 1, 128]).unwrap();
        assert_eq!(mux.output, [0, 0, 0, 1, 0, 1, 128]);
    }
}
