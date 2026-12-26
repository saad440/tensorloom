//! Consistency checks for the diagram renderers and the json
//! round trip.
//!
//! The renderers are guarded by structural containment
//! assertions plus byte-stability across a serde round trip: a
//! diagram saved to json and reloaded must render to exactly the
//! same bytes.

use tensorloom::diagram::Diagram;
use tensorloom::index::{Arrow, Index};
use tensorloom::network::TensorNetwork;
use tensorloom::render::{DiagramRenderer, Dot, Svg, WireList};
use tensorloom::tensor::Tensor;

/// The 4-node chain of the network fixture's shape: legs [p,a],
/// [a,q,b], [b,r,c], [c,s]; open p,q,r,s (dim 2), bonds a,b,c
/// (dim 8). Tensor data is irrelevant to diagrams - the value
/// being checked is the STRUCTURE.
fn fixture_network() -> TensorNetwork<f64> {
    let p = Index::new(2, Arrow::Out);
    let q = Index::new(2, Arrow::Out);
    let r = Index::new(2, Arrow::Out);
    let s = Index::new(2, Arrow::Out);
    let a = Index::new(8, Arrow::In);
    let b = Index::new(8, Arrow::In);
    let c = Index::new(8, Arrow::In);

    let mut net = TensorNetwork::new();
    net.add_tensor(Tensor::from_fn(&[p.clone(), a.clone()], |_| 0.0))
        .unwrap();
    net.add_tensor(Tensor::from_fn(&[a.clone(), q.clone(), b.clone()], |_| 0.0))
        .unwrap();
    net.add_tensor(Tensor::from_fn(&[b.clone(), r.clone(), c.clone()], |_| 0.0))
        .unwrap();
    net.add_tensor(Tensor::from_fn(&[c.clone(), s.clone()], |_| 0.0))
        .unwrap();
    net
}

fn renderings(diagram: &Diagram) -> [(&'static str, String); 3] {
    [
        ("wires", WireList.render(diagram)),
        ("dot", Dot.render(diagram)),
        ("svg", Svg.render(diagram)),
    ]
}

#[test]
fn json_round_trip_preserves_renderings_and_validates_reloads() {
    let net = fixture_network();
    let diagram = net.to_diagram().unwrap();

    // The canonical-order invariant crosses the IR seam: open
    // edges read by ascending label are the canonical open-leg
    // order (p, q, r, s).
    let open_labels: Vec<&str> = diagram
        .open_edges()
        .iter()
        .map(|edge| edge.label.as_str())
        .collect();
    assert_eq!(open_labels, vec!["e0", "e2", "e4", "e6"]);

    // Structural containment: each format carries the facts of
    // the chain (spot checks, not an exhaustive description).
    let rendered = renderings(&diagram);
    let wires = &rendered[0].1;
    let dot = &rendered[1].1;
    let svg = &rendered[2].1;
    assert!(wires.contains("wire listing: 4 nodes, 7 edges, 4 open"));
    assert!(wires.contains("e1 (dim 8): n0 -- n1"));
    assert!(svg.contains("<circle cx=\"260.0\" cy=\"80.0\""));
    assert!(svg.contains(">e1 (8)<"));
    assert!(dot.contains("graph diagram {"));
    assert!(dot.contains("n0 -- n1 [label=\"e1 (dim 8)\"];"));
    assert!(dot.contains("style=dashed"));

    // File export: render_to_file writes exactly the bytes render
    // returns.
    let path = std::env::temp_dir().join("tensorloom-diagram-export.wires");
    WireList
        .render_to_file(&diagram, &path)
        .expect("writing the export file should succeed");
    let written = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written, *wires);

    // serde round trip: json -> reload (unvalidated) ->
    // revalidate via Diagram::new -> all three renderings
    // byte-identical to the originals. This is what makes the IR
    // self-contained: nothing about the rendering depends on
    // process state that a file trip would lose.
    let json = serde_json::to_string_pretty(&diagram).unwrap();
    let reloaded: Diagram = serde_json::from_str(&json).unwrap();
    let revalidated = Diagram::new(reloaded.nodes().to_vec(), reloaded.edges().to_vec()).unwrap();
    let re_rendered = renderings(&revalidated);
    for ((name, output), (_, again)) in rendered.iter().zip(re_rendered.iter()) {
        assert_eq!(output, again, "round trip diverged for {name}");
    }

    // Tamper: rename ONE node in the json (its wire endpoints
    // keep referencing the old name) and the reload must be
    // rejected at Diagram::new - never rendered.
    let tampered = json.replace("\"name\": \"n1\"", "\"name\": \"ghost\"");
    let reloaded: Diagram = serde_json::from_str(&tampered).unwrap();
    let checked = Diagram::new(reloaded.nodes().to_vec(), reloaded.edges().to_vec());
    assert!(matches!(
        checked,
        Err(tensorloom::diagram::DiagramError::UnknownEndpoint { .. })
    ));
}
