fn main() {
    println!("| field | offset | bytes |");
    println!("| --- | --- | --- |");
    for (name, offset, len) in astrals_sim::legend::layout_rows() {
        println!("| `{name}` | {offset} | {len} |");
    }
    println!();
    println!("total {}", astrals_sim::legend::snapshot_len());
}
