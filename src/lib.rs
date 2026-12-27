use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

pub mod attacks;
pub mod board;
pub mod compression;
pub mod eval_net;
pub mod evaluation;
pub mod game;
pub mod moves;
pub mod rights;
pub mod search;
pub mod simd;
pub mod tiles;
mod utils;

// Initialize panic hook for better error messages in WASM
#[cfg(feature = "debug")]
#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

use board::PlayerColor;
use game::GameState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Classical,
    ConfinedClassical,
    ClassicalPlus,
    CoaIP,
    CoaIPHO,
    CoaIPRO,
    CoaIPNO,
    Palace,
    Pawndard,
    Core,
    Standarch,
    SpaceClassic,
    Space,
    Abundance,
    PawnHorde,
    Knightline,
    Obstocean,
    Chess,
    // Custom variant that uses all fairy leapers
    ScatteredLeapers,
    // Custom variants that uses more than 1 king
    DoubleKingClassical,
    DoubleKingChess,
    TripleKingMaze,     // variant created by Nikita
    AllPiecesClassical, // Classical setup, allpiecescaptured win condition (tests base eval)
}

impl Variant {
    #[cfg(any(test, not(target_arch = "wasm32"), feature = "bench_positions"))]
    pub fn starting_icn(&self) -> &'static str {
        match self {
            Variant::Classical => {
                "w 0/100 1 (8|1) P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|R1,1+|R8,1+|r1,8+|r8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+"
            }
            Variant::ConfinedClassical => {
                "w 0/100 1 (8|1) -1000000000000000,1000000000000009,-1000000000000000,1000000000000009 P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|R1,1+|R8,1+|r1,8+|r8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+|ob0,0|ob0,1|ob0,2|ob0,7|ob0,8|ob0,9|ob9,0|ob9,1|ob9,2|ob9,7|ob9,8|ob9,9|ob1,0|ob2,0|ob3,0|ob4,0|ob5,0|ob6,0|ob7,0|ob8,0|ob1,9|ob2,9|ob3,9|ob4,9|ob5,9|ob6,9|ob7,9|ob8,9"
            }
            Variant::ClassicalPlus => {
                "w 0/100 1 (8|1) p1,9+|p2,9+|p3,9+|p6,9+|p7,9+|p8,9+|p0,8+|r1,8+|n2,8|b3,8|q4,8|k5,8+|b6,8|n7,8|r8,8+|p9,8+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p3,5+|p6,5+|P3,4+|P6,4+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P0,1+|R1,1+|N2,1|B3,1|Q4,1|K5,1+|B6,1|N7,1|R8,1+|P9,1+|P1,0+|P2,0+|P3,0+|P6,0+|P7,0+|P8,0+"
            }
            Variant::CoaIP => {
                "w 0/100 1 (8;n,b,r,q,gu,ch,ha|1;n,b,r,q,gu,ch,ha) P-2,1+|P-1,2+|P0,2+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P9,2+|P10,2+|P11,1+|P-4,-6+|P-3,-5+|P-2,-4+|P-1,-5+|P0,-6+|P9,-6+|P10,-5+|P11,-4+|P12,-5+|P13,-6+|p-2,8+|p-1,7+|p0,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p9,7+|p10,7+|p11,8+|p-4,15+|p-3,14+|p-2,13+|p-1,14+|p0,15+|p9,15+|p10,14+|p11,13+|p12,14+|p13,15+|HA-2,-6|HA11,-6|ha-2,15|ha11,15|R-1,1|R10,1|r-1,8|r10,8|CH0,1|CH9,1|ch0,8|ch9,8|GU1,1+|GU8,1+|gu1,8+|gu8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+"
            }
            Variant::CoaIPHO => {
                "w 0/100 1 (8;n,b,r,q,gu,ch,ha,hu|1;n,b,r,q,gu,ch,ha,hu) p-4,14+|ha-2,14|p0,14+|p9,14+|ha11,14|p13,14+|p-3,13+|p-1,13+|p10,13+|p12,13+|p-2,12+|p11,12+|gu-1,9|hu0,9|ch1,9|ch8,9|hu9,9|gu10,9|p-1,8+|p0,8+|r1,8+|n2,8|b3,8|q4,8|k5,8+|b6,8|n7,8|r8,8+|p9,8+|p10,8+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P-1,1+|P0,1+|R1,1+|N2,1|B3,1|Q4,1|K5,1+|B6,1|N7,1|R8,1+|P9,1+|P10,1+|GU-1,0|HU0,0|CH1,0|CH8,0|HU9,0|GU10,0|P-2,-3+|P11,-3+|P-3,-4+|P-1,-4+|P10,-4+|P12,-4+|P-4,-5+|HA-2,-5|P0,-5+|P9,-5+|HA11,-5|P13,-5+"
            }
            Variant::CoaIPRO => {
                "w 0/100 1 (8;n,b,r,q,gu,ch,ro|1;n,b,r,q,gu,ch,ro) P-2,1+|P-1,2+|P0,2+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P9,2+|P10,2+|P11,1+|P-4,-6+|P-3,-5+|P-2,-4+|P-1,-5+|P0,-6+|P9,-6+|P10,-5+|P11,-4+|P12,-5+|P13,-6+|p-2,8+|p-1,7+|p0,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p9,7+|p10,7+|p11,8+|p-4,15+|p-3,14+|p-2,13+|p-1,14+|p0,15+|p9,15+|p10,14+|p11,13+|p12,14+|p13,15+|R-1,1|R10,1|r-1,8|r10,8|CH0,1|CH9,1|ch0,8|ch9,8|GU1,1+|GU8,1+|gu1,8+|gu8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+|RO-2,-6|RO11,-6|ro-2,15|ro11,15"
            }
            Variant::CoaIPNO => {
                "w 0/100 1 (8;n,b,r,q,gu,ch,nr|1;n,b,r,q,gu,ch,nr) P-2,1+|P-1,2+|P0,2+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P9,2+|P10,2+|P11,1+|P-4,-6+|P-3,-5+|P-2,-4+|P-1,-5+|P0,-6+|P9,-6+|P10,-5+|P11,-4+|P12,-5+|P13,-6+|p-2,8+|p-1,7+|p0,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p9,7+|p10,7+|p11,8+|p-4,15+|p-3,14+|p-2,13+|p-1,14+|p0,15+|p9,15+|p10,14+|p11,13+|p12,14+|p13,15+|R-1,1|R10,1|r-1,8|r10,8|CH0,1|CH9,1|ch0,8|ch9,8|GU1,1+|GU8,1+|gu1,8+|gu8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+|nr-2,16|nr11,16|NR-2,-7|NR11,-7"
            }
            Variant::Palace => {
                "w 0/100 1 (4;n,b,r,q,am|2;n,b,r,q,am) K4,1|Q5,1|P6,2+|P5,2+|P4,2+|P3,2+|P2,2+|P1,2+|p1,4+|p2,4+|p3,4+|p4,4+|p5,4+|p6,4+|N6,1|AM3,1|Q2,1|N1,1|n1,5|n6,5|k4,5|q5,5|q2,5|am3,5|P6,-1+|P7,-1+|P8,-1+|P9,-1+|P1,-1+|P0,-1+|P-1,-1+|P-2,-1+|P2,-2+|P-3,-2+|P5,-2+|P10,-2+|p7,7+|p6,7+|p8,7+|p9,7+|p1,7+|p0,7+|p-1,7+|p-2,7+|p-3,8+|p2,8+|p5,8+|p10,8+|r-1,8|r-2,8|r8,8|r9,8|R8,-2|R9,-2|R-1,-2|R-2,-2|B0,-2|B1,-2|B7,-2|B6,-2|b0,8|b1,8|b7,8|b6,8"
            }
            Variant::Pawndard => {
                "w 0/100 1 (8|1) b4,14|b5,14|r4,12|r5,12|p2,10+|p3,10+|p6,10+|p7,10+|p1,9+|p8,9+|p0,8+|n2,8|n3,8|k4,8|q5,8|n6,8|n7,8|p9,8+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|P1,5+|p2,5+|P3,5+|p6,5+|P7,5+|p8,5+|p1,4+|P2,4+|p3,4+|P6,4+|p7,4+|P8,4+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P0,1+|N2,1|N3,1|Q4,1|K5,1|N6,1|N7,1|P9,1+|P1,0+|P8,0+|P2,-1+|P3,-1+|P6,-1+|P7,-1+|R4,-3|R5,-3|B4,-5|B5,-5"
            }
            Variant::Core => {
                "w 0/100 1 (8|1) p-1,10+|p3,10+|p4,10+|p5,10+|p6,10+|p10,10+|p0,9+|p9,9+|n0,8|r1,8+|n2,8|b3,8|q4,8|k5,8+|b6,8|n7,8|r8,8+|n9,8|p-2,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p11,7+|p-3,6+|p12,6+|p1,5+|P2,5+|P7,5+|p8,5+|P1,4+|p2,4+|p7,4+|P8,4+|P-3,3+|P12,3+|P-2,2+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P11,2+|N0,1|R1,1+|N2,1|B3,1|Q4,1|K5,1+|B6,1|N7,1|R8,1+|N9,1|P0,0+|P9,0+|P-1,-1+|P3,-1+|P4,-1+|P5,-1+|P6,-1+|P10,-1+"
            }
            Variant::Standarch => {
                "w 0/100 1 (8;n,b,r,q,ch,ar|1;n,b,r,q,ch,ar) p4,11+|p5,11+|p1,10+|p2,10+|p3,10+|p6,10+|p7,10+|p8,10+|p0,9+|ar4,9|ch5,9|p9,9+|p0,8+|r1,8+|n2,8|b3,8|q4,8|k5,8+|b6,8|n7,8|r8,8+|p9,8+|p0,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p9,7+|P0,2+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P9,2+|P0,1+|R1,1+|N2,1|B3,1|Q4,1|K5,1+|B6,1|N7,1|R8,1+|P9,1+|P0,0+|AR4,0|CH5,0|P9,0+|P1,-1+|P2,-1+|P3,-1+|P6,-1+|P7,-1+|P8,-1+|P4,-2+|P5,-2+"
            }
            Variant::SpaceClassic => {
                "w 0/100 1 (8|1) p-3,18+|r2,18|b4,18|b5,18|r7,18|p12,18+|p-4,17+|p13,17+|p-5,16+|p14,16+|p3,9+|p4,9+|p5,9+|p6,9+|n3,8|k4,8|q5,8|n6,8|p-6,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p-8,6+|p-7,6+|p16,6+|p17,6+|p-9,5+|p18,5+|P-9,4+|P18,4+|P-8,3+|P-7,3+|P16,3+|P17,3+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P15,2+|N3,1|K4,1|Q5,1|N6,1|P3,0+|P4,0+|P5,0+|P6,0+|P-5,-7+|P14,-7+|P-4,-8+|P13,-8+|P-3,-9+|R2,-9|B4,-9|B5,-9|R7,-9|P12,-9+"
            }
            Variant::Space => {
                "w 0/100 1 (4;n,b,r,q,ha,ce,ar,ch|-3;n,b,r,q,ha,ce,ar,ch) q4,31|ch4,23|p-12,18+|b4,18|p20,18+|p-11,17+|ar-10,17|p0,17+|b4,17|p8,17+|ar18,17|p19,17+|p-11,16+|p-10,16+|p-1,16+|p9,16+|p18,16+|p19,16+|p-1,15+|r0,15|ha4,15|r8,15|p9,15+|p3,6+|p4,6+|p5,6+|p2,5+|k4,5|p6,5+|n1,4|ce4,4|n7,4|p-10,3+|p-1,3+|p0,3+|p2,3+|p3,3+|p4,3+|p5,3+|p6,3+|p8,3+|p9,3+|p-12,2+|p-11,2+|p19,2+|p20,2+|p-13,1+|p21,1+|P-13,0+|P21,0+|P-12,-1+|P-11,-1+|P19,-1+|P20,-1+|P-1,-2+|P0,-2+|P2,-2+|P3,-2+|P4,-2+|P5,-2+|P6,-2+|P8,-2+|P9,-2+|P18,-2+|N1,-3|CE4,-3|N7,-3|P2,-4+|K4,-4|P6,-4+|P3,-5+|P4,-5+|P5,-5+|P-1,-14+|R0,-14|HA4,-14|R8,-14|P9,-14+|P-11,-15+|P-10,-15+|P-1,-15+|P9,-15+|P18,-15+|P19,-15+|P-11,-16+|AR-10,-16|P0,-16+|B4,-16|P8,-16+|AR18,-16|P19,-16+|P-12,-17+|B4,-17|P20,-17+|CH4,-22|Q4,-30"
            }
            Variant::Abundance => {
                "w 0/100 1 (6;n,b,r,q,gu,ha,ch|-6;n,b,r,q,gu,ha,ch) p-3,10+|ha-2,10|ha-1,10|r0,10|ha1,10|ha2,10|p3,10+|p-2,9+|p-1,9+|p1,9+|p2,9+|p-5,6+|gu-4,6|r-3,6+|b-2,6|b-1,6|k0,6+|b1,6|b2,6|r3,6+|gu4,6|p5,6+|p-4,5+|gu-3,5|n-1,5|q0,5|n1,5|gu3,5|p4,5+|p-3,4+|p-2,4+|gu-1,4|ch0,4|gu1,4|p2,4+|p3,4+|p-1,3+|p0,3+|p1,3+|P-1,-3+|P0,-3+|P1,-3+|P-3,-4+|P-2,-4+|GU-1,-4|CH0,-4|GU1,-4|P2,-4+|P3,-4+|P-4,-5+|GU-3,-5|N-1,-5|Q0,-5|N1,-5|GU3,-5|P4,-5+|P-5,-6+|GU-4,-6|R-3,-6+|B-2,-6|B-1,-6|K0,-6+|B1,-6|B2,-6|R3,-6+|GU4,-6|P5,-6+|P-2,-9+|P-1,-9+|P1,-9+|P2,-9+|P-3,-10+|HA-2,-10|HA-1,-10|R0,-10|HA1,-10|HA2,-10|P3,-10+"
            }
            Variant::PawnHorde => {
                "w 0/100 1 (2|-7) checkmate,allpiecescaptured k5,2+|q4,2|r1,2+|n7,2|n2,2|r8,2+|b3,2|b6,2|P2,-1+|P3,-1+|P6,-1+|P7,-1+|P1,-2+|P2,-2+|P4,-2+|P5,-2+|P6,-2+|P7,-2+|P8,-2+|P1,-3+|P2,-3+|P4,-3+|P5,-3+|P6,-3+|P7,-3+|P8,-3+|P1,-4+|P2,-4+|P4,-4+|P5,-4+|P6,-4+|P7,-4+|P8,-4+|P1,-5+|P2,-5+|P4,-5+|P5,-5+|P6,-5+|P7,-5+|P8,-5+|P1,-6+|P2,-6+|P4,-6+|P5,-6+|P6,-6+|P7,-6+|P8,-6+|P3,-2+|P3,-3+|P3,-4+|P3,-5+|P3,-6+|P1,-7+|P2,-7+|P3,-7+|P4,-7+|P5,-7+|P6,-7+|P7,-7+|P8,-7+|P0,-6+|P0,-7+|P9,-6+|P9,-7+|p9,2+|p1,1+|p2,1+|p3,1+|p4,1+|p5,1+|p6,1+|p7,1+|p8,1+|p0,2+"
            }
            Variant::Knightline => {
                "w 0/100 1 (8;n,q|1;n,q) k5,8|n3,8|n4,8|n6,8|n7,8|p-5,7+|p-4,7+|p-3,7+|p-2,7+|p-1,7+|p0,7+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|p9,7+|p10,7+|p11,7+|p12,7+|p13,7+|p14,7+|p15,7+|K5,1|N3,1|N4,1|N6,1|N7,1|P-5,2+|P-4,2+|P-3,2+|P-2,2+|P-1,2+|P0,2+|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|P9,2+|P10,2+|P11,2+|P12,2+|P13,2+|P14,2+|P15,2+"
            }
            Variant::Obstocean => {
                "w 0/100 1 (8|1) -6,15,-3,12 ob-6,12|ob-5,12|ob-4,12|ob-3,12|ob-2,12|ob-1,12|ob0,12|ob1,12|ob2,12|ob3,12|ob4,12|ob5,12|ob6,12|ob7,12|ob8,12|ob9,12|ob10,12|ob11,12|ob12,12|ob13,12|ob14,12|ob15,12|ob-6,11|ob-5,11|ob-4,11|ob-3,11|ob-2,11|ob-1,11|ob0,11|ob1,11|ob2,11|ob3,11|ob4,11|ob5,11|ob6,11|ob7,11|ob8,11|ob9,11|ob10,11|ob11,11|ob12,11|ob13,11|ob14,11|ob15,11|ob-6,10|ob-5,10|ob-4,10|ob-3,10|ob-2,10|ob-1,10|ob0,10|ob1,10|ob2,10|ob3,10|ob4,10|ob5,10|ob6,10|ob7,10|ob8,10|ob9,10|ob10,10|ob11,10|ob12,10|ob13,10|ob14,10|ob15,10|ob-6,9|ob-5,9|ob-4,9|ob-3,9|ob-2,9|ob-1,9|ob0,9|ob1,9|ob2,9|ob3,9|ob4,9|ob5,9|ob6,9|ob7,9|ob8,9|ob9,9|ob10,9|ob11,9|ob12,9|ob13,9|ob14,9|ob15,9|ob-6,8|ob-5,8|ob-4,8|ob-3,8|ob-2,8|ob-1,8|ob0,8|r1,8+|n2,8|b3,8|q4,8|k5,8+|b6,8|n7,8|r8,8+|ob9,8|ob10,8|ob11,8|ob12,8|ob13,8|ob14,8|ob15,8|ob-6,7|ob-5,7|ob-4,7|ob-3,7|ob-2,7|ob-1,7|ob0,7|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|ob9,7|ob10,7|ob11,7|ob12,7|ob13,7|ob14,7|ob15,7|ob-6,6|ob-5,6|ob-4,6|ob-3,6|ob-2,6|ob-1,6|ob0,6|ob1,6|ob2,6|ob3,6|ob4,6|ob5,6|ob6,6|ob7,6|ob8,6|ob9,6|ob10,6|ob11,6|ob12,6|ob13,6|ob14,6|ob15,6|ob-6,5|ob-5,5|ob-4,5|ob-3,5|ob-2,5|ob-1,5|ob0,5|ob1,5|ob2,5|ob3,5|ob4,5|ob5,5|ob6,5|ob7,5|ob8,5|ob9,5|ob10,5|ob11,5|ob12,5|ob13,5|ob14,5|ob15,5|ob-6,4|ob-5,4|ob-4,4|ob-3,4|ob-2,4|ob-1,4|ob0,4|ob1,4|ob2,4|ob3,4|ob4,4|ob5,4|ob6,4|ob7,4|ob8,4|ob9,4|ob10,4|ob11,4|ob12,4|ob13,4|ob14,4|ob15,4|ob-6,3|ob-5,3|ob-4,3|ob-3,3|ob-2,3|ob-1,3|ob0,3|ob1,3|ob2,3|ob3,3|ob4,3|ob5,3|ob6,3|ob7,3|ob8,3|ob9,3|ob10,3|ob11,3|ob12,3|ob13,3|ob14,3|ob15,3|ob-6,2|ob-5,2|ob-4,2|ob-3,2|ob-2,2|ob-1,2|ob0,2|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|ob9,2|ob10,2|ob11,2|ob12,2|ob13,2|ob14,2|ob15,2|ob-6,1|ob-5,1|ob-4,1|ob-3,1|ob-2,1|ob-1,1|ob0,1|R1,1+|N2,1|B3,1|Q4,1|K5,1+|B6,1|N7,1|R8,1+|ob9,1|ob10,1|ob11,1|ob12,1|ob13,1|ob14,1|ob15,1|ob-6,0|ob-5,0|ob-4,0|ob-3,0|ob-2,0|ob-1,0|ob0,0|ob1,0|ob2,0|ob3,0|ob4,0|ob5,0|ob6,0|ob7,0|ob8,0|ob9,0|ob10,0|ob11,0|ob12,0|ob13,0|ob14,0|ob15,0|ob-6,-1|ob-5,-1|ob-4,-1|ob-3,-1|ob-2,-1|ob-1,-1|ob0,-1|ob1,-1|ob2,-1|ob3,-1|ob4,-1|ob5,-1|ob6,-1|ob7,-1|ob8,-1|ob9,-1|ob10,-1|ob11,-1|ob12,-1|ob13,-1|ob14,-1|ob15,-1|ob-6,-2|ob-5,-2|ob-4,-2|ob-3,-2|ob-2,-2|ob-1,-2|ob0,-2|ob1,-2|ob2,-2|ob3,-2|ob4,-2|ob5,-2|ob6,-2|ob7,-2|ob8,-2|ob9,-2|ob10,-2|ob11,-2|ob12,-2|ob13,-2|ob14,-2|ob15,-2|ob-6,-3|ob-5,-3|ob-4,-3|ob-3,-3|ob-2,-3|ob-1,-3|ob0,-3|ob1,-3|ob2,-3|ob3,-3|ob4,-3|ob5,-3|ob6,-3|ob7,-3|ob8,-3|ob9,-3|ob10,-3|ob11,-3|ob12,-3|ob13,-3|ob14,-3|ob15,-3"
            }
            Variant::Chess => {
                "w 0/100 1 (8|1) 1,8,1,8 P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|R1,1+|R8,1+|r1,8+|r8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+"
            }
            Variant::ScatteredLeapers => {
                "w 0/100 1 (8|1) P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P7,2+|P8,2+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|R1,1+|r1,8+|r8,8+|B3,1|B6,1|b3,8|b6,8|GU2,1|gu2,8|K5,1+|k5,8+|gu7,8|P11,1+|P-2,1+|P-5,0+|P14,0+|p-2,8+|p-5,9+|p11,8+|p14,9+|nr4,9|NR4,0|CA9,-2|ca9,11|ca0,11|ze-3,12|ze12,12|ZE12,-3|GI-5,-6|GI14,-6|gi14,15|gi-5,15|ha-1,14|ha10,14|P6,2+|RO7,-6|p8,7+|ZE-3,-3|CA0,-2|GU7,1|R8,1+|HA10,-5|HA-1,-5|ro7,15"
            }
            Variant::DoubleKingClassical => {
                "w 0/100 1 (8|1) allroyalscaptured,allroyalscaptured k5,8+|k4,8+|n2,8|n7,8|r1,8+|r8,8+|b3,8|b6,8|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|K5,1+|K4,1+|N2,1|N7,1|R1,1+|R8,1+|B3,1|B6,1|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+"
            }
            Variant::DoubleKingChess => {
                "w 0/100 1 (8|1) 1,8,1,8 k5,8+|k4,8+|n2,8|n7,8|r1,8+|r8,8+|b3,8|b6,8|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|K5,1+|K4,1+|N2,1|N7,1|R1,1+|R8,1+|B3,1|B6,1|P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+"
            }
            Variant::AllPiecesClassical => {
                "w 0/100 1 (8|1) allpiecescaptured,allpiecescaptured P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|R1,1+|R8,1+|r1,8+|r8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+"
            }
            Variant::TripleKingMaze => {
                "w 0/200 1 (8|1) -8,18,-8,17 checkmate,allroyalscaptured vo0,0|vo1,0|vo2,0|vo3,0|vo4,0|vo5,0|vo10,0|vo0,9|vo10,1|vo10,2|vo10,9|vo9,9|vo6,9|vo8,9|vo7,9|vo0,8|vo0,7|vo0,4|vo0,3|vo10,6|vo10,5|vo3,9|vo3,6|vo3,5|vo3,4|vo3,3|vo7,5|vo7,4|vo7,3|vo4,9|vo5,9|vo6,0|vo7,0|vo-2,7|vo-1,7|vo11,2|vo12,2|vo-6,12|vo-6,11|vo-6,6|vo-6,5|vo-6,2|vo-6,-1|vo-6,-2|vo-6,-3|vo16,-3|vo16,-2|vo16,-1|vo16,2|vo16,4|vo16,7|vo16,10|vo16,11|vo16,12|vo-3,4|vo-3,3|vo-3,2|vo-3,1|vo-3,-3|vo-3,0|vo-3,7|vo-3,9|vo-3,8|vo13,2|vo13,1|vo13,0|vo13,5|vo13,6|vo13,7|vo13,8|vo13,9|vo0,-3|vo1,-3|vo2,-3|vo5,-3|vo8,12|vo9,12|vo10,12|vo-3,12|vo0,12|vo10,-3|vo13,-3|vo13,12|vo0,14|vo0,13|vo10,-4|vo10,-5|vo15,7|vo-5,2|vo-4,2|vo-3,-4|vo-3,-5|vo13,14|vo13,13|vo-6,10|vo16,3|vo-6,7|vo6,-3|vo7,-3|vo3,12|vo4,12|vo5,12|vo-8,-6|vo-7,-6|vo-6,-6|vo-3,-6|vo13,15|vo16,15|vo17,15|vo18,15|vo-2,-6|vo-1,-6|vo0,-6|vo1,-6|vo2,-6|vo3,-6|vo7,-6|vo8,-6|vo9,-6|vo10,-6|vo0,15|vo1,15|vo2,15|vo3,15|vo7,15|vo8,15|vo9,15|vo10,15|vo11,15|vo12,15|vo11,-6|vo12,-6|vo13,-6|vo16,-6|vo17,-6|vo18,-6|vo-3,15|vo-2,15|vo-1,15|vo-8,15|vo-7,15|vo-6,15|vo7,6|vo14,7|k5,7|k-8,17|k18,17|q5,17|n14,14|n-4,14|n14,8|n0,11|n0,10|n10,11|n10,10|r-8,14|r-7,13|r-2,8|r-1,8|r17,13|r18,14|r5,16|b5,6|b4,13|b6,13|b-7,17|b-7,16|b17,17|b17,16|b7,7|b3,7|p4,8+|p5,8+|p6,8+|p15,6+|p-5,8+|p1,9+|p2,9+|p8,8+|p9,8+|p-8,8+|p-7,8+|p17,4+|p18,4+|K5,2|K-8,-8|K18,-8|Q5,-8|N14,-5|N-4,-5|N-4,1|N10,-1|N10,-2|N0,-1|N0,-2|R17,-4|R11,1|R12,1|R18,-5|R-8,-5|R-7,-4|R5,-7|B5,3|B4,-4|B6,-4|B5,-2|B-7,-7|B-7,-8|B17,-7|B17,-8|B7,2|B3,2|P4,1+|P5,1+|P6,1+|P15,1+|P-5,3+|P8,0+|P9,0+|P1,1+|P2,1+|P17,1+|P18,1+|P-8,5+|P-7,5+|b5,11"
            }
        }
    }

    pub fn to_str(&self) -> &'static str {
        match self {
            Variant::Classical => "Classical",
            Variant::ConfinedClassical => "Confined_Classical",
            Variant::ClassicalPlus => "Classical_Plus",
            Variant::CoaIP => "CoaIP",
            Variant::CoaIPHO => "CoaIP_HO",
            Variant::CoaIPRO => "CoaIP_RO",
            Variant::CoaIPNO => "CoaIP_NO",
            Variant::Palace => "Palace",
            Variant::Pawndard => "Pawndard",
            Variant::Core => "Core",
            Variant::Standarch => "Standarch",
            Variant::SpaceClassic => "Space_Classic",
            Variant::Space => "Space",
            Variant::Abundance => "Abundance",
            Variant::PawnHorde => "Pawn_Horde",
            Variant::Knightline => "Knightline",
            Variant::Obstocean => "Obstocean",
            Variant::Chess => "Chess",
            Variant::ScatteredLeapers => "Scattered_Leapers",
            Variant::DoubleKingClassical => "Double_King_Classical",
            Variant::DoubleKingChess => "Double_King_Chess",
            Variant::TripleKingMaze => "Triple_King_Maze",
            Variant::AllPiecesClassical => "All_Pieces_Classical",
        }
    }

    /// Returns `None` for variants that are recognized but intentionally have no
    /// engine-side representation (e.g. Omega), and `Some(Variant::Classical)` as the
    /// catch-all fallback for anything unrecognized.
    pub fn parse(s: &str) -> Option<Self> {
        let normalized = s.to_lowercase().replace(' ', "_");
        match normalized.as_str() {
            "classical" => Some(Variant::Classical),
            "confined_classical" => Some(Variant::ConfinedClassical),
            "classical_plus" | "classical+" => Some(Variant::ClassicalPlus),
            "coaip" | "chess_on_an_infinite_plane" => Some(Variant::CoaIP),
            "coaip_ho" | "chess_on_an_infinite_plane_-_huygens_option" => Some(Variant::CoaIPHO),
            "coaip_ro" | "chess_on_an_infinite_plane_-_roses_option" => Some(Variant::CoaIPRO),
            "coaip_no" | "chess_on_an_infinite_plane_-_knightriders_option" => {
                Some(Variant::CoaIPNO)
            }
            "palace" => Some(Variant::Palace),
            "pawndard" => Some(Variant::Pawndard),
            "core" => Some(Variant::Core),
            "standarch" => Some(Variant::Standarch),
            "space_classic" => Some(Variant::SpaceClassic),
            "space" => Some(Variant::Space),
            "abundance" => Some(Variant::Abundance),
            "pawn_horde" => Some(Variant::PawnHorde),
            "knightline" => Some(Variant::Knightline),
            "obstocean" => Some(Variant::Obstocean),
            "chess" => Some(Variant::Chess),
            "scattered_leapers" => Some(Variant::ScatteredLeapers),
            "double_king_classical" => Some(Variant::DoubleKingClassical),
            "double_king_chess" => Some(Variant::DoubleKingChess),
            "triple_king_maze" => Some(Variant::TripleKingMaze),
            "all_pieces_classical" => Some(Variant::AllPiecesClassical),
            "omega" => None,
            _ => Some(Variant::Classical), // Default fallback
        }
    }

    /// How fast to spend the clock: more where games are usually decided by move 35, less
    /// where the decision comes around move 70.
    fn pace(&self) -> f64 {
        match self {
            Variant::Classical
            | Variant::ConfinedClassical
            | Variant::SpaceClassic
            | Variant::DoubleKingClassical
            | Variant::AllPiecesClassical => crate::search::params::t_p_class() as f64 / 100.0,
            Variant::Chess | Variant::DoubleKingChess => crate::search::params::t_p_chess() as f64 / 100.0,
            Variant::ClassicalPlus => crate::search::params::t_p_plus() as f64 / 100.0,
            Variant::Palace | Variant::Obstocean => crate::search::params::t_p_palobs() as f64 / 100.0,
            Variant::Core | Variant::Knightline => crate::search::params::t_p_core() as f64 / 100.0,
            Variant::CoaIP
            | Variant::CoaIPHO
            | Variant::CoaIPRO
            | Variant::CoaIPNO => crate::search::params::t_p_coaip() as f64 / 100.0,
            Variant::Standarch
            | Variant::ScatteredLeapers => crate::search::params::t_p_stand() as f64 / 100.0,
            _ => crate::search::params::t_p_open() as f64 / 100.0,
        }
    }

    pub fn get_default_bounds(&self) -> (i64, i64, i64, i64) {
        match self {
            Variant::Chess => (1, 8, 1, 8),
            Variant::Obstocean => (-6, 15, -3, 12),
            Variant::DoubleKingChess => (1, 8, 1, 8),
            Variant::TripleKingMaze => (-8, 18, -8, 17),
            _ => (
                -1_000_000_000_000_000,
                1_000_000_000_000_000,
                -1_000_000_000_000_000,
                1_000_000_000_000_000,
            ),
        }
    }
}

impl std::str::FromStr for Variant {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Variant::parse(s).ok_or(())
    }
}

#[wasm_bindgen]
extern "C" {
    fn alert(s: &str);
    #[wasm_bindgen(js_namespace = console)]
    pub fn log(s: &str);
    #[wasm_bindgen(js_namespace = console)]
    pub fn group(s: &str);
    #[wasm_bindgen(js_namespace = console)]
    pub fn groupEnd();
}

#[wasm_bindgen]
pub fn reset_engine_state() {
    #[cfg(feature = "multithreading")]
    crate::search::stop_analysis_helpers();
    crate::search::reset_search_state();
}

/// Retires all detached Lazy SMP analysis helpers and aborts any in-flight search.
/// Call when the analysis of a position is finished (or on stop), so idle helper
/// threads don't keep burning CPU. No-op on single-threaded builds.
#[wasm_bindgen]
pub fn stop_analysis_helpers() {
    #[cfg(feature = "multithreading")]
    crate::search::stop_analysis_helpers();
}

/// Byte offset of the global stop flag inside wasm linear memory. On shared-memory
/// builds the main thread aborts an in-flight search by writing a non-zero byte here,
/// which the search polls every node batch and each new search clears.
#[wasm_bindgen]
pub fn stop_flag_ptr() -> u32 {
    &crate::search::GLOBAL_STOP as *const _ as u32
}

/// Sets the transposition table size in MB (clamped to 1..=64).
/// Takes effect immediately for the calling thread's local TT; the shared TT
/// (multithreaded build) only honors it if called before the first search.
#[wasm_bindgen]
pub fn set_hash_size(mb: u32) {
    crate::search::set_tt_size_mb(mb as usize);
}

/// The engine's version, baked in from Cargo.toml at compile time.
#[wasm_bindgen]
pub fn engine_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// Lazy SMP via wasm-bindgen-rayon (shared memory thread pool)
#[cfg(all(target_arch = "wasm32", feature = "multithreading"))]
pub use wasm_bindgen_rayon::init_thread_pool;

#[derive(Serialize, Deserialize)]
pub struct JsMove {
    pub from: String, // "x,y"
    pub to: String,   // "x,y"
    pub promotion: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct JsMoveWithEval {
    pub from: String, // "x,y"
    pub to: String,   // "x,y"
    pub promotion: Option<String>,
    pub eval: i32, // reported centipawns (`search::report_cp`) from side-to-move's perspective
    pub depth: usize, // depth limit requested
    /// Depth the calling thread completed, and nodes summed over every search thread.
    pub completed_depth: usize,
    pub nodes: u64,
}

#[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
#[derive(Serialize)]
pub struct JsEvalWithFeatures {
    pub eval: i32,
    pub features: crate::evaluation::base::EvalFeatures,
}

/// A single PV line for MultiPV output
#[derive(Serialize, Deserialize)]
pub struct JsPVLine {
    pub from: String, // "x,y"
    pub to: String,   // "x,y"
    pub promotion: Option<String>,
    pub eval: i32, // reported centipawns (`search::report_cp`) from side-to-move's perspective
    pub depth: usize, // depth searched
    pub pv: Vec<String>, // full PV as array of "x,y->x,y" strings
}

#[derive(Deserialize)]
pub struct JsEngineConfig {
    pub strength_level: Option<u32>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
}

/// Options for [`Engine::analyse`].
#[derive(Deserialize)]
pub struct JsAnalyseOptions {
    /// Number of principal variations to search (1..=legal move count).
    pub multi_pv: Option<usize>,
    /// Depth cap for this analysis (defaults to the maximum, [`search::MAX_PLY`]).
    pub max_depth: Option<usize>,
    /// Depth to resume iterative deepening at (defaults to 1). Pass `last_reached + 1`
    /// on successive slices of the same position so the search keeps deepening instead
    /// of re-walking from depth 1.
    pub start_depth: Option<usize>,
    /// Time budget of this slice in milliseconds, a hard limit that may cut a depth short
    /// (only completed depths are reported); 0 or absent runs until `max_depth` completes.
    pub slice_ms: Option<u64>,
    /// Node budget per search thread, a hard limit like `slice_ms`. Only applies without one.
    pub max_nodes: Option<u64>,
}

/// One principal variation of an analysis update.
/// Moves are site-format compact tokens (`"x,y>x,y"`, promotions `"=Q"`/`"=q"` by mover color).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JsAnalysisLine {
    pub moves: Vec<String>,
    /// Reported centipawns (`search::report_cp`) from the side-to-move's perspective.
    /// Absent when mating.
    pub cp: Option<i32>,
    /// The internal score behind `cp`, for consumers calibrated on it (fair-play evidence).
    /// Absent when mating.
    pub raw_cp: Option<i32>,
    /// Full moves to mate from the side-to-move's perspective (negative = getting mated).
    pub mate: Option<i32>,
}

/// A streamed analysis update (per completed depth) or the final slice summary.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JsAnalysisInfo {
    pub depth: u32,
    pub seldepth: u32,
    pub nodes: f64,
    pub nps: f64,
    pub time_ms: f64,
    /// TT fill in permille (0-1000).
    pub hashfull: u32,
    pub lines: Vec<JsAnalysisLine>,
}

/// Formats a move as the site's compact ICN token, casing the promotion
/// abbreviation by the mover's color (white uppercase, black lowercase).
fn move_to_site_token(m: &crate::moves::Move) -> String {
    let mut token = format!("{},{}>{},{}", m.from.x, m.from.y, m.to.x, m.to.y);
    if let Some(promotion) = m.promotion {
        let code = promotion.to_site_code();
        if m.piece.color() == PlayerColor::Black {
            token.push_str(&format!("={}", code.to_lowercase()));
        } else {
            token.push_str(&format!("={}", code));
        }
    }
    token
}

/// Splits an engine score into reported cp (given [`search::report_scale`] of the root) or
/// mate for JS consumption.
fn split_score(score: i32, report_scale: i32) -> (Option<i32>, Option<i32>) {
    use crate::search::{MATE_SCORE, MATE_VALUE};
    if score > MATE_SCORE {
        (None, Some((MATE_VALUE - score + 1) / 2))
    } else if score < -MATE_SCORE {
        (None, Some(-((MATE_VALUE + score + 1) / 2)))
    } else {
        (Some(search::report_cp(score, report_scale)), None)
    }
}

/// A line as site tokens on the original board: through `lifter` when the position was
/// compressed, which cuts it at its first move that can't be mapped back faithfully.
fn line_tokens(lifter: Option<&compression::Lifter>, line: &[moves::Move]) -> Vec<String> {
    match lifter {
        Some(lifter) => lifter.lift_line(line),
        None => line.iter().map(move_to_site_token).collect(),
    }
}

/// A token's squares, `"x,y"` each.
fn token_squares(token: &str) -> (String, String) {
    let (from, to) = token.split_once('>').unwrap();
    (from.to_string(), to.split('=').next().unwrap().to_string())
}

/// Converts an engine PV line into the JS-facing struct.
fn pv_line_to_js(
    lifter: Option<&compression::Lifter>,
    line: &search::PVLine,
    report_scale: i32,
) -> JsAnalysisLine {
    let (cp, mate) = split_score(line.score, report_scale);
    JsAnalysisLine {
        moves: line_tokens(lifter, &line.pv),
        cp,
        raw_cp: cp.map(|_| line.score),
        mate,
    }
}

/// Converts a [`search::DepthInfo`] into the JS-facing struct.
fn build_js_info(
    lifter: Option<&compression::Lifter>,
    info: &search::DepthInfo,
    report_scale: i32,
) -> JsAnalysisInfo {
    JsAnalysisInfo {
        depth: info.depth as u32,
        seldepth: info.seldepth as u32,
        nodes: info.nodes as f64,
        nps: info.nps as f64,
        time_ms: info.time_ms as f64,
        hashfull: info.hashfull,
        lines: info
            .lines
            .iter()
            .map(|l| pv_line_to_js(lifter, l, report_scale))
            .collect(),
    }
}

#[derive(Deserialize, Serialize, Clone, Copy)]
pub struct JsClock {
    pub wtime: u64,
    pub btime: u64,
    pub winc: u64,
    pub binc: u64,
}

#[cfg(target_arch = "wasm32")]
fn get_random_seed() -> u64 {
    (js_sys::Math::random() * (u32::MAX as f64)) as u64
        ^ ((js_sys::Math::random() * (u32::MAX as f64)) as u64).rotate_left(32)
}

#[cfg(not(target_arch = "wasm32"))]
fn get_random_seed() -> u64 {
    use std::time::SystemTime;
    let duration = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    duration.as_nanos() as u64
}

#[wasm_bindgen]
pub struct Engine {
    game: GameState,
    /// Maps moves back to the original board when the position had to be compressed.
    lifter: Option<compression::Lifter>,
    clock: Option<JsClock>,
    strength_level: Option<u32>,
}

/// The game an ICN describes, brought within the engine's coordinates, and how to map its moves
/// back when that took compression.
fn load_icn(icn: &str) -> Result<(GameState, Option<compression::Lifter>), compression::Refusal> {
    let limit = compression::Big::from(moves::PLAY_BORDER_CAP);
    Ok(match compression::prepare(icn, &limit)? {
        Some(compressed) => (compressed.game(), Some(compressed.lifter)),
        None => {
            let mut game = GameState::new();
            game.setup_position_from_icn(icn);
            (game, None)
        }
    })
}

impl Engine {
    /// A move of the engine's position as a site token on the original board, or `None` when it
    /// can't be mapped back faithfully.
    pub fn move_token(&self, m: &moves::Move) -> Option<String> {
        line_tokens(self.lifter.as_ref(), std::slice::from_ref(m)).pop()
    }

    fn js_move(&self, m: &moves::Move) -> Option<JsMove> {
        let (from, to) = token_squares(&self.move_token(m)?);
        Some(JsMove {
            from,
            to,
            promotion: m.promotion.map(|p| p.to_str().to_string()),
        })
    }
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen]
    pub fn from_icn(icn_string: &str, config: JsValue) -> Result<Engine, JsValue> {
        let options: JsEngineConfig = serde_wasm_bindgen::from_value(config)?;
        let (game, lifter) =
            load_icn(icn_string).map_err(|r| JsValue::from_str(&format!("{r:?}")))?;

        let strength_level = options.strength_level;

        let clock = if let (Some(wtime), Some(btime)) = (options.wtime, options.btime) {
            Some(JsClock {
                wtime,
                btime,
                winc: options.winc.unwrap_or(0),
                binc: options.binc.unwrap_or(0),
            })
        } else {
            None
        };

        Ok(Engine {
            game,
            lifter,
            clock,
            strength_level,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Engine {
    pub fn new_native(icn_string: &str) -> Engine {
        Engine::from_icn_native(icn_string, None)
    }

    /// Panics on a position no compression brings within reach; see [`Engine::try_from_icn_native`].
    pub fn from_icn_native(icn_string: &str, strength_level: Option<u32>) -> Engine {
        Engine::try_from_icn_native(icn_string, strength_level)
            .expect("position beyond the engine's reach")
    }

    pub fn try_from_icn_native(
        icn_string: &str,
        strength_level: Option<u32>,
    ) -> Result<Engine, compression::Refusal> {
        let (game, lifter) = load_icn(icn_string)?;
        Ok(Engine {
            game,
            lifter,
            clock: None,
            strength_level,
        })
    }

    pub fn set_clock(&mut self, wtime: u64, btime: u64, winc: u64, binc: u64) {
        self.clock = Some(JsClock {
            wtime,
            btime,
            winc,
            binc,
        });
    }

    pub fn game_mut(&mut self) -> &mut GameState {
        &mut self.game
    }

    pub fn search_native(
        &mut self,
        time_limit_ms: u32,
        max_depth: Option<usize>,
        silent: bool,
        noise_amp: Option<i32>,
        seed: Option<u64>,
    ) -> Option<(crate::moves::Move, i32, crate::search::SearchStats)> {
        let (opt_time, max_time, is_soft_limit) =
            if time_limit_ms == 0 && max_depth.is_some() && self.clock.is_none() {
                (u128::MAX, u128::MAX, true)
            } else {
                self.effective_time_limit_ms(time_limit_ms)
            };
        let depth = max_depth.unwrap_or(50).clamp(1, 100);
        let strength = self.strength_level;

        let effective_seed = seed.unwrap_or_else(get_random_seed);
        crate::search::set_global_params(effective_seed, noise_amp);

        if strength.is_some_and(|s| s < crate::search::MAX_SITE_SKILL) {
            crate::search::get_best_move_limited(
                &mut self.game,
                depth,
                opt_time,
                max_time,
                strength,
                silent,
                is_soft_limit,
            )
        } else {
            crate::search::get_best_move_parallel(
                &mut self.game,
                depth,
                opt_time,
                max_time,
                silent,
                is_soft_limit,
            )
        }
    }

    pub fn current_pv_native(&mut self, depth: usize) -> String {
        crate::search::GLOBAL_SEARCHER.with(|cell| {
            let opt = cell.borrow();
            if let Some(searcher) = opt.as_ref() {
                searcher.format_pv(&mut self.game, depth)
            } else {
                String::new()
            }
        })
    }
}

#[wasm_bindgen]
impl Engine {
    pub fn get_best_move(&mut self) -> JsValue {
        if let Some((best_move, _eval, _stats)) =
            search::get_best_move(&mut self.game, 50, u128::MAX, false, true)
        {
            match self.js_move(&best_move) {
                Some(js_move) => serde_wasm_bindgen::to_value(&js_move).unwrap(),
                None => JsValue::NULL,
            }
        } else {
            JsValue::NULL
        }
    }

    #[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
    #[wasm_bindgen]
    pub fn evaluate_with_features(&mut self) -> JsValue {
        crate::evaluation::reset_eval_features();
        let eval = crate::evaluation::evaluate(&self.game);
        let features = crate::evaluation::snapshot_eval_features();
        serde_wasm_bindgen::to_value(&JsEvalWithFeatures { eval, features }).unwrap()
    }

    /// Set evaluation parameters from a JSON string.
    #[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
    #[wasm_bindgen]
    pub fn set_eval_params(&self, json: &str) -> bool {
        crate::evaluation::set_eval_params_from_json(json)
    }

    /// Get current evaluation parameters as a JSON string.
    #[cfg(any(feature = "param_tuning", feature = "eval_tuning"))]
    #[wasm_bindgen]
    pub fn get_eval_params(&self) -> String {
        crate::evaluation::get_eval_params_as_json()
    }

    /// Set search parameters from a JSON string.
    #[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
    #[wasm_bindgen]
    pub fn set_search_params(&self, json: &str) -> bool {
        crate::search::params::set_search_params_from_json(json)
    }

    /// Get current search parameters as a JSON string.
    #[cfg(any(feature = "param_tuning", feature = "search_tuning"))]
    #[wasm_bindgen]
    pub fn get_search_params(&self) -> String {
        crate::search::params::get_search_params_as_json()
    }

    /// Derive an effective time limit for this move from the current clock and game state.
    fn effective_time_limit_ms(&self, requested_limit_ms: u32) -> (u128, u128, bool) {
        // Below this many increments of base clock, spend this fraction of the
        // increment per move so the clock stops shrinking and long games survive.
        const LOW_CLOCK_SURVIVE_INC_MULT: u64 = 6;
        const LOW_CLOCK_SURVIVE_FRAC: f64 = 0.9;

        crate::search::set_clock_cap_ms(u64::MAX);
        let Some(clock) = self.clock else {
            // No clock info: use the fixed per-move limit as a soft limit.
            // The search can use up to this time freely without flagging risk.
            let limit = requested_limit_ms as u128;
            return (limit, limit, true);
        };

        // Decide which side's clock to use.
        let (remaining_ms_raw, inc_ms_raw) = match self.game.turn {
            PlayerColor::White => (clock.wtime, clock.winc),
            PlayerColor::Black => (clock.btime, clock.binc),
            // Neutral side-to-move should not happen; fall back to
            // the requested limit as soft.
            PlayerColor::Neutral => {
                let limit = requested_limit_ms as u128;
                return (limit, limit, true);
            }
        };

        // If there is no usable clock information, use requested limit as soft.
        if remaining_ms_raw == 0 && inc_ms_raw == 0 {
            let limit = requested_limit_ms as u128;
            return (limit, limit, true);
        }

        // Handle zero remaining time with positive increment (increment-only)
        let remaining_ms = if remaining_ms_raw > 0 {
            remaining_ms_raw
        } else {
            // At least give ourselves a small buffer based on increment.
            inc_ms_raw.max(500)
        };

        let inc_ms = inc_ms_raw;

        // Dynamic Time Allocation
        // Calculates optimal and maximum thinking time based on remaining budget.

        // Move overhead for communication latency
        let move_overhead: u64 = if std::env::var("SHORT").is_ok() { 5 } else { 50 };

        // Calculate scaled time (remaining time minus one move overhead)
        let scaled_time = remaining_ms.saturating_sub(move_overhead);

        // centiMTG = moves-to-go * 100. Games here run far past a chess clock's ~50-move
        // assumption (32k-corpus median 224 plies); assuming too few remain front-loads
        // the clock, decaying 9.5s to 1.4s with no recovery.
        let centi_mtg: i64 = if scaled_time >= 1000 {
            crate::search::params::t_mtg() as i64 * 100
        } else {
            ((scaled_time as f64) * crate::search::params::t_mtg() as f64 / 10.0) as i64
        };
        let centi_mtg = centi_mtg.max(100); // At least 1 move expected

        // timeLeft: total time we can use considering increment and overhead
        // Formula: remaining + inc * (MTG - 1) - overhead * (2 + MTG)
        // Division by 100 because centiMTG is in centimoves
        let time_left = (remaining_ms as i64
            + (inc_ms as i64 * (centi_mtg - 100) - move_overhead as i64 * (200 + centi_mtg)) / 100)
            .max(1) as f64;

        // Logarithmic in the total budget, so longer time controls do not overspend
        // their base allocation: 0.816 for a 10s game, 1.56 for a 40m one.
        let original_time_adjust = (0.3128 * time_left.max(1.0).log10() - 0.4354).max(0.1);

        // Log-based time constants for adaptive scaling
        let log_time_sec = (scaled_time as f64 / 1000.0).max(0.001).log10();

        // Optimum and maximum time constants
        let opt_constant = (0.0032116 + 0.000321123 * log_time_sec).min(0.00508017);
        let max_constant = (3.3977 + 3.0395 * log_time_sec).max(2.94761);

        // Game ply estimation based on fullmove number
        // In chess, typically ply = (fullmove_number - 1) * 2 + (is_black ? 1 : 0)
        let ply = self
            .game
            .fullmove_number
            .saturating_sub(1)
            .saturating_mul(2) as f64
            + if self.game.turn == PlayerColor::Black {
                1.0
            } else {
                0.0
            };

        // optScale: percentage of timeLeft to use for this move
        // Multiply by originalTimeAdjust to prevent overspending
        let opt_scale = ((0.0121431 + (ply + 2.94693_f64).powf(crate::search::params::t_plyexp() as f64 / 1000.0) * 63_f64.powf(0.461073 - crate::search::params::t_plyexp() as f64 / 1000.0) * opt_constant)
            .min(crate::search::params::t_optcap() as f64 / 1000.0 * remaining_ms as f64 / time_left))
            * original_time_adjust
            * 0.9
            * self.game.variant.map_or(1.0, |v| v.pace())
            * {
                // Ahead on the clock, a move may cost more.
                let (own, other) = if self.game.turn == PlayerColor::White { (clock.wtime, clock.btime) } else { (clock.btime, clock.wtime) };
                1.0 + crate::search::params::t_lead() as f64 / 100.0 * (own as f64 - other as f64) / (own + other).max(1) as f64
            };

        // maxScale: multiplier from optimum to maximum
        // Stockfish caps the whole sum, not just the constant.
        let max_scale = (max_constant + ply / 11.9847).min(6.67704) * crate::search::params::t_maxmult() as f64 / 100.0;

        // Calculate optimum and maximum allocations
        let optimum = (opt_scale * time_left) as u64;
        let maximum = ((max_scale * optimum as f64)
            .min(0.825179 * remaining_ms as f64 - move_overhead as f64)
            - 10.0)
            .max(0.0) as u64;

        // Special case: opening (first move) - limit to 5 seconds
        let mut maximum = maximum;
        let mut optimum = optimum;
        if self.game.fullmove_number == 1 && self.game.variant.is_some() {
            maximum = maximum.min(5000);
            optimum = optimum.min(5000);
        }

        // Apply sensible bounds
        let min_think_ms: u64 = 10;
        let optimum = optimum.max(min_think_ms);
        let maximum = maximum.max(optimum); // Maximum should never be less than optimum

        // Final safety cap: never exceed 82.5% of remaining time
        let absolute_cap = ((remaining_ms as f64) * 0.825 - move_overhead as f64) as u64;
        crate::search::set_clock_cap_ms(absolute_cap.max(min_think_ms));
        let optimum = optimum.min(absolute_cap.max(min_think_ms));
        let maximum = maximum.min(absolute_cap.max(min_think_ms));

        // Long infinite-chess games outrun the allocator's ~50-move horizon, so
        // near flag time spend under the increment instead of the 82.5% cap.
        let (optimum, maximum) =
            if inc_ms > 0 && remaining_ms < inc_ms.saturating_mul(LOW_CLOCK_SURVIVE_INC_MULT) {
                // Reserve the move overhead here too: spawn/reply latency is charged
                // against the clock, so an unreserved 0.9*inc budget drains it.
                let survive = ((inc_ms as f64 * LOW_CLOCK_SURVIVE_FRAC) as u64)
                    .saturating_sub(move_overhead)
                    .max(inc_ms / 4)
                    .max(min_think_ms);
                (optimum.min(survive), maximum.min(survive))
            } else {
                (optimum, maximum)
            };

        // Timed games are hard limits (risk of flagging).
        (optimum as u128, maximum as u128, false)
    }

    /// Timed search. This also exposes the search evaluation as an `eval` field alongside the move,
    /// so callers can reuse the same search for adjudication.
    #[wasm_bindgen]
    pub fn get_best_move_with_time(
        &mut self,
        time_limit_ms: u32,
        silent: Option<bool>,
        max_depth: Option<usize>,
        noise_amp: Option<i32>,
        seed: Option<u64>,
    ) -> JsValue {
        let (opt_time, max_time, is_soft_limit) =
            if time_limit_ms == 0 && max_depth.is_some() && self.clock.is_none() {
                // If explicit depth is requested with 0 time, treat as infinite time (fixed depth search)
                (u128::MAX, u128::MAX, true)
            } else {
                self.effective_time_limit_ms(time_limit_ms)
            };
        let silent = silent.unwrap_or(false);
        let depth = max_depth.unwrap_or(50).clamp(1, 50);
        let strength = self.strength_level;

        #[cfg(target_arch = "wasm32")]
        {
            if !silent {
                let pre_stats = crate::search::get_current_tt_stats();
                use crate::log;
                let variant = self
                    .game
                    .variant
                    .map_or("unknown".to_string(), |v| format!("{:?}", v));

                let tt_cap = pre_stats.tt_capacity;
                let tt_used = pre_stats.tt_used;
                let tt_fill = pre_stats.tt_fill_permille;

                if let Some(clock) = self.clock {
                    let side = match self.game.turn {
                        PlayerColor::White => "w",
                        PlayerColor::Black => "b",
                        PlayerColor::Neutral => "n",
                    };
                    log(&format!(
                        "info timealloc side {} wtime {} btime {} winc {} binc {} limit {} soft {} variant {} tt_cap {} tt_used {} tt_fill {}",
                        side,
                        clock.wtime,
                        clock.btime,
                        clock.winc,
                        clock.binc,
                        opt_time,
                        is_soft_limit,
                        variant,
                        tt_cap,
                        tt_used,
                        tt_fill,
                    ));
                } else {
                    log(&format!(
                        "info timealloc no_clock requested_limit {} effective_limit {} max_depth {:?} variant {} tt_cap {} tt_used {} tt_fill {}",
                        time_limit_ms, opt_time, max_depth, variant, tt_cap, tt_used, tt_fill,
                    ));
                }
            }
        }

        // Initialize randomness with global seed logic
        let effective_seed = seed.unwrap_or_else(get_random_seed);
        search::set_global_params(effective_seed, noise_amp);

        let report_scale = search::report_scale(&self.game);
        // Choose search path based on strength level.
        let (best_move, eval, nodes) =
            if strength.is_some_and(|s| s < crate::search::MAX_SITE_SKILL) {
                // Use strength limited search (uses global seed we just set)
                if let Some((bm, ev, stats)) = search::get_best_move_limited(
                    &mut self.game,
                    depth,
                    opt_time,
                    max_time,
                    strength,
                    silent,
                    is_soft_limit,
                ) {
                    (bm, ev, stats.nodes)
                } else {
                    return JsValue::NULL;
                }
            } else {
                // Normal search: use parallel version (handles both single and multi-threaded)
                if let Some((bm, ev, stats)) = search::get_best_move_parallel(
                    &mut self.game,
                    depth,
                    opt_time,
                    max_time,
                    silent,
                    is_soft_limit,
                ) {
                    (bm, ev, stats.nodes)
                } else {
                    return JsValue::NULL;
                }
            };

        let Some(JsMove { from, to, .. }) = self.js_move(&best_move) else {
            return JsValue::NULL;
        };
        let js_move = JsMoveWithEval {
            from,
            to,
            promotion: best_move.promotion.map(|p| p.to_str().to_string()),
            eval: search::report_cp(eval, report_scale),
            depth,
            completed_depth: search::get_completed_depth(),
            nodes,
        };
        serde_wasm_bindgen::to_value(&js_move).unwrap()
    }

    /// MultiPV-enabled timed search. Returns an array of PV lines
    #[wasm_bindgen]
    pub fn get_best_moves_multipv(
        &mut self,
        time_limit_ms: u32,
        multi_pv: Option<usize>,
        silent: Option<bool>,
    ) -> JsValue {
        let (opt_time, max_time, is_soft_limit) = self.effective_time_limit_ms(time_limit_ms);
        let silent = silent.unwrap_or(false);
        let multi_pv = multi_pv.unwrap_or(1).max(1);

        let report_scale = search::report_scale(&self.game);
        let result = search::get_best_moves_multipv(
            &mut self.game,
            50,
            opt_time,
            max_time,
            multi_pv,
            silent,
            is_soft_limit,
        );

        // Convert to JS-friendly format
        let js_lines: Vec<JsPVLine> = result
            .lines
            .iter()
            .filter_map(|line| {
                // Format PV as array of "x,y->x,y" strings, each promotion's code appended.
                let pv_strings: Vec<String> = line_tokens(self.lifter.as_ref(), &line.pv)
                    .iter()
                    .map(|token| {
                        token
                            .replacen('>', "->", 1)
                            .replacen('=', "", 1)
                            .to_uppercase()
                    })
                    .collect();
                let JsMove { from, to, .. } = self.js_move(&line.mv)?;
                Some(JsPVLine {
                    from,
                    to,
                    promotion: line.mv.promotion.map(|p| p.to_str().to_string()),
                    eval: search::report_cp(line.score, report_scale),
                    depth: line.depth,
                    pv: pv_strings,
                })
            })
            .collect();

        serde_wasm_bindgen::to_value(&js_lines).unwrap_or(JsValue::NULL)
    }

    /// Replaces the engine's position from an ICN string, keeping the persistent
    /// searcher (and its transposition table) warm.
    pub fn set_position(&mut self, icn_string: &str) -> Result<(), JsValue> {
        let (game, lifter) =
            load_icn(icn_string).map_err(|r| JsValue::from_str(&format!("{r:?}")))?;
        (self.game, self.lifter) = (game, lifter);
        Ok(())
    }

    /// Runs one time-sliced MultiPV analysis, invoking `on_info` after every completed
    /// depth and returning the slice's final info. Call repeatedly to deepen; abort
    /// mid-slice via [`stop_flag_ptr`] on shared-memory builds.
    pub fn analyse(&mut self, options: JsValue, on_info: js_sys::Function) -> JsValue {
        let options: JsAnalyseOptions = match serde_wasm_bindgen::from_value(options) {
            Ok(o) => o,
            Err(_) => JsAnalyseOptions {
                multi_pv: None,
                max_depth: None,
                start_depth: None,
                slice_ms: None,
                max_nodes: None,
            },
        };
        search::set_node_limit(options.max_nodes.unwrap_or(0));
        let multi_pv = options.multi_pv.unwrap_or(1).clamp(1, 16);
        #[rustfmt::skip]
        let max_depth = options.max_depth.unwrap_or(search::MAX_PLY).clamp(1, search::MAX_PLY);
        let start_depth = options.start_depth.unwrap_or(1).clamp(1, max_depth);
        let slice_ms = match options.slice_ms.unwrap_or(0) {
            0 => u128::MAX, // Unlimited: run until max_depth completes (deterministic).
            ms => (ms as u128).clamp(50, 600_000),
        };

        let lifter = self.lifter.clone();
        let report_scale = search::report_scale(&self.game);
        let mut callback = |info: &search::DepthInfo| {
            let js_info =
                serde_wasm_bindgen::to_value(&build_js_info(lifter.as_ref(), info, report_scale))
                    .unwrap_or(JsValue::NULL);
            let _ = on_info.call1(&JsValue::NULL, &js_info);
        };

        // Detached Lazy SMP helpers fill the shared TT while this thread runs the
        // sliced MultiPV analysis. They spawn once per position, search through the
        // worker's JS yields, and retire only when the epoch bumps.
        #[cfg(all(target_arch = "wasm32", feature = "multithreading"))]
        {
            // Helpers = pool size - 1, within the wasm memory budget.
            let num_threads = search::wasm_search_threads();
            if num_threads > 1 {
                search::init_shared_tt();
                search::USE_SHARED_TT.store(true, std::sync::atomic::Ordering::Relaxed);

                // New position, a resume with no batch alive (e.g. "go deeper" after the helpers
                // retired at done), or a new MultiPV count: retire any previous batch, launch a
                // fresh one. Helpers have no depth limit, as in Stockfish: one that stopped at
                // the target would idle through the main thread's last and longest depth.
                let settings = (search::MAX_PLY, multi_pv);
                let respawn = {
                    let mut live = search::HELPER_SETTINGS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let changed = *live != settings;
                    *live = settings;
                    changed
                };
                if start_depth <= 1
                    || search::HELPERS_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0
                    || respawn
                {
                    search::adopt_main_eval_kind(&self.game, slice_ms);
                    let epoch =
                        search::HELPER_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    search::GLOBAL_STOP.store(false, std::sync::atomic::Ordering::Relaxed);
                    for i in 1..num_threads {
                        let game_clone = self.game.clone();
                        rayon::spawn(move || {
                            search::helper_run(game_clone, epoch, i, search::MAX_PLY, multi_pv)
                        });
                    }
                }

                // Each streamed depth shows the thread vote's winner, as the slice summary
                // does, so the two never alternate between different threads' lines.
                let mut voted_callback =
                    |info: &search::DepthInfo| match search::voted_analysis_lines(info.lines) {
                        Some(lines) => callback(&search::DepthInfo {
                            lines: &lines,
                            ..*info
                        }),
                        None => callback(info),
                    };
                let mut result = search::analyse_position(
                    &mut self.game,
                    max_depth,
                    start_depth,
                    slice_ms,
                    multi_pv,
                    &mut voted_callback,
                );
                search::vote_analysis_lines(&mut result);
                return self.analysis_result_to_js(&result);
            }
        }

        let result = search::analyse_position(
            &mut self.game,
            max_depth,
            start_depth,
            slice_ms,
            multi_pv,
            &mut callback,
        );
        self.analysis_result_to_js(&result)
    }

    pub fn perft(&mut self, depth: usize) -> u64 {
        self.game.perft(depth)
    }

    /// Returns all legal moves as a JS array of {from: "x,y", to: "x,y", promotion: string|null}
    pub fn get_legal_moves_js(&mut self) -> JsValue {
        // Filtering cannot recover a move the cached candidate list omitted.
        let mut pseudo_legal = moves::MoveList::new();
        self.game.get_pseudo_legal_moves_into(&mut pseudo_legal);
        let mut legal_moves: Vec<JsMove> = Vec::new();

        for m in pseudo_legal {
            let undo = self.game.make_move(&m);
            let illegal = self.game.is_move_illegal();
            self.game.undo_move(&m, undo);

            if !illegal && let Some(js_move) = self.js_move(&m) {
                legal_moves.push(js_move);
            }
        }

        serde_wasm_bindgen::to_value(&legal_moves).unwrap_or(JsValue::NULL)
    }

    /// Returns true if the current side to move is in check.
    pub fn is_in_check(&self) -> bool {
        self.game.is_in_check()
    }

    /// Returns true if either side has sufficient material to checkmate (including helpmate)
    pub fn is_sufficient_material(&self) -> bool {
        !evaluation::insufficient_material::evaluate_insufficient_material_game_handler(&self.game)
    }
}

impl Engine {
    /// Builds the final slice summary returned by [`Engine::analyse`].
    fn analysis_result_to_js(&self, result: &search::MultiPVResult) -> JsValue {
        let depth = result.lines.first().map_or(0, |l| l.depth);
        let info = JsAnalysisInfo {
            depth: depth as u32,
            seldepth: depth as u32,
            nodes: result.stats.nodes as f64,
            nps: 0.0,
            time_ms: 0.0,
            hashfull: result.stats.tt_fill_permille,
            lines: result
                .lines
                .iter()
                .map(|l| pv_line_to_js(self.lifter.as_ref(), l, search::report_scale(&self.game)))
                .collect(),
        };
        serde_wasm_bindgen::to_value(&info).unwrap_or(JsValue::NULL)
    }

    /// Return the engine's static evaluation of the current position in centipawns,
    /// from the side-to-move's perspective (positive = advantage for side to move).
    pub fn evaluate_position(game: &GameState) -> i32 {
        crate::evaluation::evaluate(game)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::PlayerColor;

    #[test]
    fn reported_scores_are_normalized_and_mates_kept() {
        assert_eq!(split_score(250, 250), (Some(100), None));
        assert_eq!(split_score(-750, 250), (Some(-300), None));
        assert_eq!(split_score(search::MATE_VALUE - 1, 250), (None, Some(1)));
        assert_eq!(
            split_score(-(search::MATE_VALUE - 2), 250),
            (None, Some(-1))
        );
    }

    fn all_variants() -> Vec<Variant> {
        vec![
            Variant::Classical,
            Variant::ConfinedClassical,
            Variant::ClassicalPlus,
            Variant::CoaIP,
            Variant::CoaIPHO,
            Variant::CoaIPRO,
            Variant::CoaIPNO,
            Variant::Palace,
            Variant::Pawndard,
            Variant::Core,
            Variant::Standarch,
            Variant::SpaceClassic,
            Variant::Space,
            Variant::Abundance,
            Variant::PawnHorde,
            Variant::Knightline,
            Variant::Obstocean,
            Variant::Chess,
            Variant::ScatteredLeapers,
            Variant::DoubleKingClassical,
            Variant::DoubleKingChess,
            Variant::TripleKingMaze,
        ]
    }

    #[test]
    fn variant_round_trips_and_starting_positions_exist() {
        for variant in all_variants() {
            let canonical = variant.to_str();
            assert_eq!(Variant::parse(canonical), Some(variant));
            assert!(!variant.starting_icn().is_empty());
        }
    }

    #[test]
    fn variant_aliases_and_default_bounds_are_stable() {
        assert_eq!(
            Variant::parse("Confined Classical"),
            Some(Variant::ConfinedClassical)
        );
        assert_eq!(
            Variant::parse("Chess on an Infinite Plane - Huygens Option"),
            Some(Variant::CoaIPHO)
        );
        assert_eq!(
            Variant::parse("Chess on an Infinite Plane - Roses Option"),
            Some(Variant::CoaIPRO)
        );
        assert_eq!(
            Variant::parse("Chess on an Infinite Plane - Knightriders Option"),
            Some(Variant::CoaIPNO)
        );
        assert_eq!(
            Variant::parse("Chess on an Infinite Plane"),
            Some(Variant::CoaIP)
        );
        assert_eq!(Variant::parse("Classical+"), Some(Variant::ClassicalPlus));
        assert_eq!(
            Variant::parse("not a real variant"),
            Some(Variant::Classical)
        );
        assert_eq!(Variant::parse("Omega"), None);

        assert_eq!(Variant::Chess.get_default_bounds(), (1, 8, 1, 8));
        assert_eq!(Variant::Obstocean.get_default_bounds(), (-6, 15, -3, 12));
        assert_eq!(Variant::DoubleKingChess.get_default_bounds(), (1, 8, 1, 8));
        assert_eq!(
            Variant::TripleKingMaze.get_default_bounds(),
            (-8, 18, -8, 17)
        );
        assert_eq!(
            Variant::Space.get_default_bounds(),
            (
                -1_000_000_000_000_000,
                1_000_000_000_000_000,
                -1_000_000_000_000_000,
                1_000_000_000_000_000,
            )
        );
    }

    #[test]
    fn native_engine_search_and_pv_work_on_fixed_depth() {
        let mut engine = Engine::from_icn_native(Variant::Chess.starting_icn(), Some(2));
        let best = engine.search_native(0, Some(1), true, Some(0), Some(1234));

        assert!(best.is_some());
        assert!(!engine.current_pv_native(1).is_empty());
    }

    #[test]
    fn native_engine_mutation_and_position_queries_work() {
        let mut engine = Engine::new_native(Variant::Chess.starting_icn());
        assert_eq!(engine.perft(1), 20);
        assert!(engine.is_sufficient_material());
        assert!(!engine.is_in_check());

        let eval = Engine::evaluate_position(engine.game_mut());
        assert!(eval.abs() < 200);

        let bare_kings = Engine::new_native("w 0/100 1 (8|1) K5,1|k5,8");
        assert!(!bare_kings.is_sufficient_material());
        assert!(!bare_kings.is_in_check());
    }

    #[test]
    fn effective_time_limit_without_clock_is_soft_limit() {
        let engine = Engine::new_native(Variant::Chess.starting_icn());
        assert_eq!(engine.effective_time_limit_ms(250), (250, 250, true));
    }

    #[test]
    fn effective_time_limit_handles_neutral_and_empty_clock_cases() {
        let mut engine = Engine::new_native(Variant::Chess.starting_icn());
        engine.set_clock(0, 0, 0, 0);
        assert_eq!(engine.effective_time_limit_ms(300), (300, 300, true));

        engine.game.turn = PlayerColor::Neutral;
        assert_eq!(engine.effective_time_limit_ms(400), (400, 400, true));
    }

    #[test]
    fn effective_time_limit_uses_increment_and_opening_cap() {
        let mut engine = Engine::new_native(Variant::Chess.starting_icn());
        engine.set_clock(0, 0, 1500, 0);

        let (optimum, maximum, is_soft) = engine.effective_time_limit_ms(0);
        assert!(!is_soft);
        assert!(optimum >= 10);
        assert!(maximum >= optimum);
        assert!(maximum <= 5000);
    }

    #[test]
    fn effective_time_limit_for_black_side_is_a_hard_limit() {
        let mut engine = Engine::new_native(Variant::Chess.starting_icn());
        engine.game.turn = PlayerColor::Black;
        engine.game.fullmove_number = 12;
        engine.set_clock(40_000, 25_000, 250, 500);

        let (optimum, maximum, is_soft) = engine.effective_time_limit_ms(100);
        assert!(!is_soft);
        assert!(optimum >= 10);
        assert!(maximum >= optimum);
        assert!(maximum < 25_000);
    }
}
