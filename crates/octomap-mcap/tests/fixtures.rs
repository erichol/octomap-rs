//! Reads files written by the official `mcap` Python writer (see `fixtures/make_fixtures.py`)
//! and files written by our own `McapWriter`.

use std::path::PathBuf;

use glam::Vec3A;
use octomap_mcap::{
    inspect, load_window, pointcloud2, tf, Filter, McapReader, McapWriter, WindowRequest,
};

const T0: u64 = 1_700_000_000_000_000_000;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn request(world: &str) -> WindowRequest {
    WindowRequest {
        topic: "/points".into(),
        start_ns: T0,
        end_ns: T0 + 1_000_000_000,
        world_frame: world.into(),
        use_tf: true,
        fallback_origin: Vec3A::ZERO,
        sensor_frame: None,
        max_frames: 100,
        max_points: 1_000_000,
        tf_tolerance_ns: 200_000_000,
    }
}

fn check(name: &str, expect_indexed: bool) {
    let mut r = McapReader::open(fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(r.is_indexed(), expect_indexed, "{name}");
    let info = inspect(&mut r).unwrap();
    assert_eq!(info.message_count, 8, "{name}");
    assert_eq!(info.t_start_ns, T0, "{name}");
    assert_eq!(info.t_end_ns, T0 + 200_001_000, "{name}");
    assert_eq!(info.pointcloud_topics.len(), 1);
    assert_eq!(info.pointcloud_topics[0].topic, "/points");
    assert_eq!(info.pointcloud_topics[0].msg_count, 3, "{name}");
    assert!(info.has_tf && info.has_tf_static, "{name}");
    assert_eq!(info.tf_frames, vec!["base_link", "lidar", "odom"], "{name}");
    assert_eq!(info.other_topics.len(), 1);
    assert_eq!(info.other_topics[0].topic, "/chatter");

    let w = load_window(&mut r, &request("odom")).unwrap();
    assert_eq!(w.frames.len(), 3, "{name}");
    assert_eq!(w.tf_missing_frames, 0);
    assert_eq!(w.points_skipped_nonfinite, 3);
    assert_eq!(w.placement, "tf");
    for (i, f) in w.frames.iter().enumerate() {
        let x = 0.5 * i as f32;
        assert!(
            f.origin.abs_diff_eq(Vec3A::new(x, 0.0, 1.0), 1e-5),
            "{name} {}",
            f.origin
        );
        assert_eq!(f.points.len(), 2);
        assert!(f.points[0].abs_diff_eq(Vec3A::new(1.0 + i as f32 + x, 0.0, 1.0), 1e-5));
        assert!(f.points[1].abs_diff_eq(Vec3A::new(x, 2.0, 1.5), 1e-5));
    }

    // A window that holds only the middle frame.
    let mut req = request("odom");
    req.start_ns = T0 + 50_000_000;
    req.end_ns = T0 + 150_000_000;
    let w = load_window(&mut r, &req).unwrap();
    assert_eq!(w.frames.len(), 1, "{name}");
    assert_eq!(w.frames[0].stamp_ns, T0 + 100_000_000);
}

#[test]
fn official_writer_zstd() {
    check("zstd.mcap", true);
}

#[test]
fn official_writer_lz4() {
    check("lz4.mcap", true);
}

#[test]
fn official_writer_unchunked() {
    check("unchunked.mcap", false);
}

#[test]
fn official_writer_without_index_or_statistics() {
    check("no_index.mcap", false);
}

#[test]
fn missing_world_frame_drops_frames_with_warning() {
    let mut r = McapReader::open(fixture("zstd.mcap")).unwrap();
    let w = load_window(&mut r, &request("map")).unwrap();
    assert_eq!(w.frames.len(), 0);
    assert_eq!(w.tf_missing_frames, 3);
    assert!(
        w.warnings.iter().any(|m| m.contains("'map' never appears")),
        "{:?}",
        w.warnings
    );
}

#[test]
fn rejects_non_mcap_and_unknown_topics() {
    let dir = std::env::temp_dir().join(format!("octomap-mcap-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.mcap");
    std::fs::write(&p, b"not an mcap file at all").unwrap();
    assert!(McapReader::open(&p).is_err());
    let mut r = McapReader::open(fixture("zstd.mcap")).unwrap();
    let mut req = request("odom");
    req.topic = "/nope".into();
    let e = load_window(&mut r, &req).unwrap_err().to_string();
    assert!(e.contains("/points"), "{e}");
    req.topic = "/chatter".into();
    assert!(load_window(&mut r, &req).is_err());
}

#[test]
fn own_writer_roundtrip() {
    let mut buf = Vec::new();
    {
        let mut w = McapWriter::new(&mut buf).unwrap();
        w.set_chunk_size(200);
        let s = w
            .add_schema(pointcloud2::SCHEMA_NAME, "ros2msg", b"")
            .unwrap();
        let t = w.add_schema(tf::SCHEMA_NAME, "ros2msg", b"").unwrap();
        let c = w.add_channel(s, "/points", "cdr").unwrap();
        let ct = w.add_channel(t, "/tf", "cdr").unwrap();
        for i in 0..20u64 {
            let msg = pointcloud2::encode_xyz(T0 + i, "map", &[[i as f32, 0.0, 0.0]]);
            w.write_message(c, i as u32, T0 + i, T0 + i, &msg).unwrap();
            let tfm = tf::encode_tf_message(&[]);
            w.write_message(ct, i as u32, T0 + i, T0 + i, &tfm).unwrap();
        }
        w.finish().unwrap();
    }
    let dir = std::env::temp_dir().join(format!("octomap-mcap-rt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("rt.mcap");
    std::fs::write(&p, &buf).unwrap();
    let mut r = McapReader::open(&p).unwrap();
    assert!(r.is_indexed());
    assert_eq!(r.statistics().message_count, 40);
    let mut seen = Vec::new();
    let f = Filter::channels(r.channels_for_topic("/points")).time_range(T0 + 5, T0 + 9);
    r.for_each_message(&f, |_, m| {
        seen.push(m.log_time - T0);
        Ok(())
    })
    .unwrap();
    seen.sort();
    assert_eq!(seen, vec![5, 6, 7, 8, 9]);
}
