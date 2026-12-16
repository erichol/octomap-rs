#![no_main]

use libfuzzer_sys::fuzz_target;
use octomap_core::OcTree;

fuzz_target!(|data: &[u8]| {
    // Parsing arbitrary untrusted bytes must never panic or overflow.
    let Ok(tree) = OcTree::from_bt_bytes(data) else {
        return;
    };

    // Any valid parsed tree must roundtrip losslessly through `.bt` serialization.
    let reencoded = tree.to_bt_bytes_const();
    let reparsed = OcTree::from_bt_bytes(&reencoded)
        .expect("re-encoded valid OcTree must always parse cleanly");

    assert_eq!(tree.len(), reparsed.len());
    assert_eq!(tree.num_leaf_nodes(), reparsed.num_leaf_nodes());
    assert_eq!(tree.resolution().to_bits(), reparsed.resolution().to_bits());

    let reencoded_twice = reparsed.to_bt_bytes_const();
    assert_eq!(
        reencoded, reencoded_twice,
        "second .bt serialization must be byte-for-byte idempotent"
    );
});
