//! Prints an overview of an MCAP file: `cargo run -p octomap-mcap --example mcap_info -- file.mcap`

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: mcap_info <file.mcap>")?;
    let mut r = octomap_mcap::McapReader::open(&path)?;
    let info = octomap_mcap::inspect(&mut r)?;
    println!(
        "{path}: {} bytes, {:.2} s, {} messages, indexed: {}",
        info.file_size_bytes,
        info.duration_sec(),
        info.message_count,
        info.indexed
    );
    for t in info
        .pointcloud_topics
        .iter()
        .chain(&info.tf_topics)
        .chain(&info.other_topics)
    {
        println!("  {:<40} {:<36} {:>8}", t.topic, t.schema, t.msg_count);
    }
    println!("  TF frames: {:?}", info.tf_frames);
    Ok(())
}
