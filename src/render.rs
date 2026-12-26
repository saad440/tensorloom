//! Renderers: a [`Diagram`] as a concrete visual representation.
//!
//! The IR - the intermediate representation, [`Diagram`] - carries
//! no format. Each renderer is a small, deterministic function from
//! diagram to `String`. Two things depend on this: the same
//! diagram always renders byte-identically, and a diagram that
//! crossed a process boundary through serde renders identically
//! to the original.
//!
//! Formats: [`WireList`] (the barebones wire listing - also the
//! `Display` form of [`Diagram`]), [`Dot`] (Graphviz DOT, which
//! delegates layout to graphviz), and [`Svg`] (hand-written SVG,
//! no dependencies). JSON needs no renderer: the IR is serde-
//! serializable, so any serde format works directly.

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, TAU};
use std::fmt;
use std::fs;
use std::path::Path;

use crate::diagram::{Diagram, DiagramEdge};

/// A drawing pass over a [`Diagram`], producing a complete document.
pub trait DiagramRenderer {
    /// Render the diagram into the renderer's format.
    fn render(&self, diagram: &Diagram) -> String;

    /// Render the diagram and write the result to `path`.
    ///
    /// Convenience over `fs::write(path, self.render(diagram))`;
    /// errors are the file-system errors of [`fs::write`]. For
    /// [`Dot`], the file contains the DOT *description* - the
    /// picture still needs a graphviz run.
    fn render_to_file(
        &self,
        diagram: &Diagram,
        path: impl AsRef<Path>,
    ) -> std::io::Result<()> {
        fs::write(path, self.render(diagram))
    }
}

/// The barebones wire listing, also [`Diagram`]'s `Display` form.
/// Deliberately not a picture: the stable, layout-free text form,
/// reproducible byte for byte across runs.
///
/// Two legend lines, then one line per edge in edge-list order.
/// Endpoints join with ` -- `; an open end prints as `*` after its
/// carrier; an edge with k endpoints prints all k names. The legend
/// repeats the open legs in result order up top, so the result's
/// legs can be read off without scanning. Legless nodes appear only
/// in the counts.
///
/// ```text
/// wire listing: 2 nodes, 3 edges, 2 open
///   each line is one leg: label (dim): node -- node
///   * marks an open end; open legs in result order: e0 e2
///   e0 (dim 2): n0 -- *
///   e1 (dim 3): n0 -- n1
///   e2 (dim 4): n1 -- *
/// ```
pub struct WireList;

/// Hand-written SVG renderer (no dependencies).
///
/// Geometry: when every node carries a `pos`, those positions are
/// the node centers; otherwise the nodes sit on a circle in
/// insertion order, starting at the top, counter-clockwise. Internal
/// edges draw as straight lines between node centers with the label
/// at the midpoint; open legs draw as short stubs radiating outward
/// from their node, labeled at the tip. Coordinates print with one
/// decimal place, so the same diagram always emits the same bytes.
pub struct Svg;

/// Graphviz DOT renderer.
///
/// Emits an undirected `graph` and leaves layout to graphviz, so
/// node positions are ignored. Open legs become dashed edges to one
/// `shape=point` pseudo-node each, named after the edge label.
pub struct Dot;

impl DiagramRenderer for WireList {
    fn render(&self, diagram: &Diagram) -> String {
        // Summary line, then two legend lines: what a wire line
        // is, and the open legs repeated in result order so the
        // result's legs can be read off without scanning.
        let open = diagram.open_edges();
        let mut out = format!(
            "wire listing: {} nodes, {} edges, {} open\n",
            diagram.nodes().len(),
            diagram.edges().len(),
            open.len(),
        );
        out.push_str("  each line is one leg: label (dim): node -- node\n");
        if open.is_empty() {
            out.push_str("  * marks an open end; open legs in result order: (none)\n");
        } else {
            let labels: Vec<&str> = open.iter().map(|edge| edge.label.as_str()).collect();
            out.push_str(&format!(
                "  * marks an open end; open legs in result order: {}\n",
                labels.join(" ")
            ));
        }
        // One line per edge in edge-list order. The carrier prints
        // first; `*` takes the phantom second position of an open
        // leg; an edge with k endpoints prints all k names.
        for edge in diagram.edges() {
            let mut names: Vec<&str> = edge.endpoints.iter().map(String::as_str).collect();
            if names.len() == 1 {
                names.push("*");
            }
            out.push_str(&format!(
                "  {} (dim {}): {}\n",
                edge.label,
                edge.dim,
                names.join(" -- ")
            ));
        }
        out
    }
}

impl DiagramRenderer for Dot {
    fn render(&self, diagram: &Diagram) -> String {
        // Layout is graphviz's job, so positions are ignored and
        // the emission is pure structure: every node declared
        // first, then every edge, then the closing brace.
        let mut out = String::from("graph diagram {\n");
        // Node declarations in insertion order. Graphviz would
        // auto-create nodes from the edges, but explicit
        // declarations keep legless nodes visible and the emission
        // order ours.
        for node in diagram.nodes() {
            out.push_str(&format!("  {};\n", node.name));
        }
        // Edges in edge-list order. An open leg has one carrier,
        // so it becomes a dashed edge to a pseudo-node named
        // open_{label} (shape=point), declared on the line right
        // after its edge. An edge with k endpoints chains all k
        // names.
        for edge in diagram.edges() {
            let label = format!("{} (dim {})", edge.label, edge.dim);
            if edge.endpoints.len() == 1 {
                let pseudo = format!("open_{}", edge.label);
                out.push_str(&format!(
                    "  {} -- {} [label=\"{}\", style=dashed];\n",
                    edge.endpoints[0], pseudo, label
                ));
                out.push_str(&format!("  {} [shape=point];\n", pseudo));
            } else {
                let names: Vec<&str> = edge.endpoints.iter().map(String::as_str).collect();
                out.push_str(&format!("  {} [label=\"{}\"];\n", names.join(" -- "), label));
            }
        }
        out.push_str("}\n");
        out
    }
}

impl DiagramRenderer for Svg {
    fn render(&self, diagram: &Diagram) -> String {
        // Centers: explicit positions when EVERY node carries
        // one; otherwise the circle layout - radius grows with
        // the node count, the first node sits at the top,
        // counter-clockwise; the minus sign is SVG's downward
        // y axis).
        let n = diagram.nodes().len();
        let all_pos = n > 0 && diagram.nodes().iter().all(|node| node.pos.is_some());
        let (origin_x, origin_y, width, height, centers) = if all_pos {
            let centers: Vec<(f64, f64)> = diagram
                .nodes()
                .iter()
                .map(|node| node.pos.expect("internal bug: all_pos checked above"))
                .collect();
            // Bounding box of the centers with a 60-unit margin,
            // snapped outward to whole units.
            let min_x = centers.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
            let max_x = centers.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
            let min_y = centers.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
            let max_y = centers.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
            let origin_x = (min_x - 60.0).floor() as i64;
            let origin_y = (min_y - 60.0).floor() as i64;
            let width = ((max_x + 60.0).ceil() as i64) - origin_x;
            let height = ((max_y + 60.0).ceil() as i64) - origin_y;
            (origin_x, origin_y, width, height, centers)
        } else {
            let radius = 120.0 + 20.0 * n.saturating_sub(1) as f64;
            let side = (2.0 * radius + 160.0) as i64;
            let center = side as f64 / 2.0;
            let centers: Vec<(f64, f64)> = (0..n)
                .map(|k| {
                    let theta = -FRAC_PI_2 - TAU * k as f64 / n as f64;
                    (center + radius * theta.cos(), center + radius * theta.sin())
                })
                .collect();
            (0, 0, side, side, centers)
        };
        let mut out = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"{} {} {} {}\">\n",
            width, height, origin_x, origin_y, width, height
        );
        let center_of = |name: &str| -> (f64, f64) {
            let k = diagram
                .nodes()
                .iter()
                .position(|node| node.name == name)
                .expect("internal bug: an endpoint names a node that is not in the diagram");
            centers[k]
        };
        let edge_by_label: HashMap<&str, &DiagramEdge> = diagram
            .edges()
            .iter()
            .map(|edge| (edge.label.as_str(), edge))
            .collect();
        // Internal edges first: chained carrier-to-carrier lines
        // (k = 2 is the normal bond; k >= 3 is the hyperedge
        // generalization), label nudged off the first segment's
        // midpoint along its normal. Open legs (one carrier) are
        // stubs in the node pass below.
        for edge in diagram.edges() {
            if edge.endpoints.len() == 1 {
                continue;
            }
            let pts: Vec<(f64, f64)> =
                edge.endpoints.iter().map(|name| center_of(name)).collect();
            for pair in pts.windows(2) {
                out.push_str(&format!(
                    "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"black\" stroke-width=\"1.5\" />\n",
                    pair[0].0, pair[0].1, pair[1].0, pair[1].1
                ));
            }
            let (dx, dy) = (pts[1].0 - pts[0].0, pts[1].1 - pts[0].1);
            let len = (dx * dx + dy * dy).sqrt();
            let (nx, ny) = if len > 0.0 {
                (-dy / len, dx / len)
            } else {
                (1.0, 0.0)
            };
            let (mid_x, mid_y) = if pts.len() == 2 {
                ((pts[0].0 + pts[1].0) / 2.0, (pts[0].1 + pts[1].1) / 2.0)
            } else {
                let sum_x: f64 = pts.iter().map(|p| p.0).sum();
                let sum_y: f64 = pts.iter().map(|p| p.1).sum();
                (sum_x / pts.len() as f64, sum_y / pts.len() as f64)
            };
            out.push_str(&format!(
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\">{} ({})</text>\n",
                mid_x + 12.0 * nx,
                mid_y + 12.0 * ny,
                edge.label,
                edge.dim
            ));
        }
        // Then each node: circle, name, and its open legs in
        // storage order as radial stubs with labels at the tips.
        // Stubs fan out around the node's radial direction (away
        // from the canvas centroid in the explicit-position case).
        for (k, node) in diagram.nodes().iter().enumerate() {
            let (cx, cy) = centers[k];
            out.push_str(&format!(
                "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"16\" fill=\"white\" stroke=\"black\" stroke-width=\"1.5\" />\n",
                cx, cy
            ));
            out.push_str(&format!(
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" dominant-baseline=\"middle\" font-size=\"14\">{}</text>\n",
                cx, cy, node.name
            ));
            let open: Vec<&DiagramEdge> = node
                .legs
                .iter()
                .filter_map(|label| edge_by_label.get(label.as_str()).copied())
                .filter(|edge| edge.endpoints.len() == 1)
                .collect();
            let m = open.len();
            let base = if all_pos {
                let cent_x = centers.iter().map(|c| c.0).sum::<f64>() / n as f64;
                let cent_y = centers.iter().map(|c| c.1).sum::<f64>() / n as f64;
                (cy - cent_y).atan2(cx - cent_x)
            } else {
                -FRAC_PI_2 - TAU * k as f64 / n as f64
            };
            for (i, edge) in open.iter().enumerate() {
                let delta = if m == 1 {
                    0.0
                } else {
                    -0.5 + i as f64 / (m - 1) as f64
                };
                let (dir_x, dir_y) = ((base + delta).cos(), (base + delta).sin());
                out.push_str(&format!(
                    "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"black\" stroke-width=\"1.5\" />\n",
                    cx, cy, cx + 36.0 * dir_x, cy + 36.0 * dir_y
                ));
                out.push_str(&format!(
                    "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\">{} ({})</text>\n",
                    cx + 50.0 * dir_x,
                    cy + 50.0 * dir_y,
                    edge.label,
                    edge.dim
                ));
            }
        }
        out.push_str("</svg>\n");
        out
    }
}

/// The wire listing ([`WireList`]) is what `Display` produces, so
/// `diagram.to_string()` is the quick look.
impl fmt::Display for Diagram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&WireList.render(self))
    }
}
