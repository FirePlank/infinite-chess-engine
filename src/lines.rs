//! Who stands next to whom on the ranks, files and diagonals of a board without edges.
//!
//! Each of the four families of lines keeps one record per piece: its place along the line
//! and the next piece either way. A line itself is only an entry point, any piece on it.
//! Lifting a piece joins its two neighbours; what it was linked to is handed to the caller,
//! who can put it back later without looking for anything. Only landing on an empty square
//! has to walk from the entry point to its place.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Number of a piece, the same in every family. 0 is no piece.
pub type Id = u16;
const NONE: Id = 0;

/// A piece found at one end of a line: (coordinate along the line, packed piece).
pub type LineEnd = Option<(i64, u8)>;

#[derive(Clone, Copy, Debug)]
struct Stand {
    coord: i64,
    up: Id,
    down: Id,
    piece: u8,
}

/// The neighbours a piece had: (up, down) in one family.
pub type Ties = (Id, Id);

/// All lines of one direction. Entry points of keys in a window lie in an array, the rest
/// in a map, which holds occupied lines only.
#[derive(Clone, Debug)]
pub struct Lines {
    base: i64,
    near: Box<[Id]>,
    far: FxHashMap<i64, Id>,
    /// By id; the first is nobody, and writes to it go unnoticed.
    stands: Vec<Stand>,
}

impl Lines {
    pub fn with_window(width: usize) -> Self {
        Lines {
            base: -(width as i64 / 2),
            near: vec![NONE; width].into_boxed_slice(),
            far: FxHashMap::default(),
            stands: vec![Stand {
                coord: 0,
                up: NONE,
                down: NONE,
                piece: 0,
            }],
        }
    }

    #[inline(always)]
    fn slot(&self, key: i64) -> Option<usize> {
        let i = key.wrapping_sub(self.base) as u64;
        (i < self.near.len() as u64).then_some(i as usize)
    }

    #[inline(always)]
    fn entry(&self, key: i64) -> Id {
        match self.slot(key) {
            // SAFETY: `slot` checked the index.
            Some(i) => unsafe { *self.near.get_unchecked(i) },
            None => self.far.get(&key).copied().unwrap_or(NONE),
        }
    }

    #[inline(always)]
    fn set_entry(&mut self, key: i64, id: Id) {
        match self.slot(key) {
            // SAFETY: as in `entry`.
            Some(i) => unsafe { *self.near.get_unchecked_mut(i) = id },
            None if id == NONE => {
                self.far.remove(&key);
            }
            None => {
                self.far.insert(key, id);
            }
        }
    }

    #[inline(always)]
    fn at(&self, id: Id) -> &Stand {
        debug_assert!((id as usize) < self.stands.len());
        // SAFETY: ids come from `SpatialIndices`, which makes a record for each.
        unsafe { self.stands.get_unchecked(id as usize) }
    }

    #[inline(always)]
    fn at_mut(&mut self, id: Id) -> &mut Stand {
        debug_assert!((id as usize) < self.stands.len());
        // SAFETY: as in `at`.
        unsafe { self.stands.get_unchecked_mut(id as usize) }
    }

    /// What a piece is from now on.
    #[inline(always)]
    pub fn rename(&mut self, id: Id, piece: u8) {
        self.at_mut(id).piece = piece;
    }

    #[inline(always)]
    pub fn piece(&self, id: Id) -> u8 {
        self.at(id).piece
    }

    /// Room for the records of one more id.
    pub fn grow(&mut self) -> Id {
        self.stands.push(self.stands[0]);
        (self.stands.len() - 1) as Id
    }

    /// The pieces above and below `coord` on the line entered at `n`, leaving out one that
    /// stands on `coord` itself.
    #[inline(always)]
    fn around(&self, mut n: Id, coord: i64) -> Ties {
        let mut s = self.at(n);
        if s.coord < coord {
            loop {
                let u = self.at(s.up);
                if s.up == NONE || u.coord > coord {
                    return (s.up, n);
                }
                if u.coord == coord {
                    return (u.up, n);
                }
                n = s.up;
                s = u;
            }
        }
        if s.coord == coord {
            return (s.up, s.down);
        }
        loop {
            let d = self.at(s.down);
            if s.down == NONE || d.coord < coord {
                return (n, s.down);
            }
            if d.coord == coord {
                return (n, d.down);
            }
            n = s.down;
            s = d;
        }
    }

    /// The piece on a square of the line `key`.
    pub fn find(&self, key: i64, coord: i64) -> Id {
        let mut n = self.entry(key);
        if n == NONE {
            return NONE;
        }
        let way_up = self.at(n).coord < coord;
        while n != NONE {
            let s = self.at(n);
            if s.coord == coord {
                return n;
            }
            n = if way_up { s.up } else { s.down };
        }
        NONE
    }

    #[inline(always)]
    fn tie(&mut self, id: Id, (up, down): Ties) {
        self.at_mut(up).down = id;
        self.at_mut(down).up = id;
    }

    /// Takes a piece off its line.
    #[inline(always)]
    pub fn lift(&mut self, id: Id, key: i64) -> Ties {
        let (up, down) = (self.at(id).up, self.at(id).down);
        self.at_mut(up).down = down;
        self.at_mut(down).up = up;
        if self.entry(key) == id {
            self.set_entry(key, if up != NONE { up } else { down });
        }
        (up, down)
    }

    /// Puts a lifted piece on an empty square.
    #[inline(always)]
    pub fn land(&mut self, id: Id, key: i64, coord: i64, piece: u8) {
        let n = self.entry(key);
        let ties = if n == NONE {
            self.set_entry(key, id);
            (NONE, NONE)
        } else {
            self.around(n, coord)
        };
        self.stand(id, coord, piece, ties);
    }

    #[inline(always)]
    fn stand(&mut self, id: Id, coord: i64, piece: u8, ties: Ties) {
        *self.at_mut(id) = Stand {
            coord,
            up: ties.0,
            down: ties.1,
            piece,
        };
        self.tie(id, ties);
    }

    /// Undoes `lift`, for a piece with the ties that `lift` gave.
    #[inline(always)]
    pub fn put_back(&mut self, id: Id, key: i64, coord: i64, piece: u8, ties: Ties) {
        if ties == (NONE, NONE) {
            self.set_entry(key, id);
        }
        self.stand(id, coord, piece, ties);
    }

    /// Moves a piece to an empty square and returns the ties it had.
    #[inline(always)]
    pub fn shift(&mut self, id: Id, from: (i64, i64), to: (i64, i64), piece: u8) -> Ties {
        let s = *self.at(id);
        if from.0 == to.0 {
            // Along its own line: nobody is passed, except by what jumps.
            let clear = (s.up == NONE || self.at(s.up).coord > to.1)
                && (s.down == NONE || self.at(s.down).coord < to.1);
            if clear {
                let m = self.at_mut(id);
                m.coord = to.1;
                m.piece = piece;
                return (s.up, s.down);
            }
        }
        let ties = self.lift(id, from.0);
        self.land(id, to.0, to.1, piece);
        ties
    }

    /// Undoes `shift` with the ties it returned.
    #[inline(always)]
    pub fn unshift(&mut self, id: Id, from: (i64, i64), to: (i64, i64), piece: u8, ties: Ties) {
        let s = *self.at(id);
        if from.0 == to.0 && (s.up, s.down) == ties {
            let m = self.at_mut(id);
            m.coord = from.1;
            m.piece = piece;
            return;
        }
        self.lift(id, to.0);
        self.put_back(id, from.0, from.1, piece, ties);
    }

    /// `id` takes the place of `other`, which keeps its own record.
    #[inline(always)]
    pub fn replace(&mut self, id: Id, other: Id, key: i64, piece: u8) {
        let s = *self.at(other);
        self.stand(id, s.coord, piece, (s.up, s.down));
        if self.entry(key) == other {
            self.set_entry(key, id);
        }
    }

    #[inline]
    pub fn get(&self, key: &i64) -> Option<Line<'_>> {
        let entry = self.entry(*key);
        (entry != NONE).then_some(Line { lines: self, entry })
    }

    /// What stands next to the square `coord` of line `key`: (up, down). `id` is the piece
    /// on it, which makes this two reads, or 0.
    #[inline(always)]
    pub fn beside(&self, id: Id, key: i64, coord: i64) -> (LineEnd, LineEnd) {
        let (up, down) = self.ties(id, key, coord);
        (self.end(up), self.end(down))
    }

    /// [`Self::beside`] plus the piece beyond each: (up, up2, down, down2).
    #[inline(always)]
    pub fn beside2(&self, id: Id, key: i64, coord: i64) -> [LineEnd; 4] {
        let (up, down) = self.ties(id, key, coord);
        // Nobody's neighbours are whatever was last written there.
        let up2 = if up != NONE { self.at(up).up } else { NONE };
        let down2 = if down != NONE {
            self.at(down).down
        } else {
            NONE
        };
        [self.end(up), self.end(up2), self.end(down), self.end(down2)]
    }

    #[inline(always)]
    fn ties(&self, id: Id, key: i64, coord: i64) -> Ties {
        if id != NONE {
            let s = self.at(id);
            return (s.up, s.down);
        }
        match self.entry(key) {
            NONE => (NONE, NONE),
            n => self.around(n, coord),
        }
    }

    #[inline(always)]
    fn end(&self, id: Id) -> LineEnd {
        let s = self.at(id);
        (id != NONE).then_some((s.coord, s.piece))
    }

    pub fn contains_key(&self, key: &i64) -> bool {
        self.entry(*key) != NONE
    }

    pub fn is_empty(&self) -> bool {
        self.far.is_empty() && self.near.iter().all(|&e| e == NONE)
    }

    /// Centres the window on `center`. No lookup can see a difference.
    pub fn recenter(&mut self, center: i64) {
        let half = self.near.len() as i64 / 2;
        if (center as i128 - (self.base as i128 + half as i128)).abs() <= 16 {
            return;
        }
        let mut entries: Vec<(i64, Id)> = self.far.drain().collect();
        for (i, e) in self.near.iter_mut().enumerate() {
            if *e != NONE {
                entries.push((self.base.wrapping_add(i as i64), std::mem::take(e)));
            }
        }
        self.base = center.wrapping_sub(half);
        for (key, id) in entries {
            self.set_entry(key, id);
        }
    }

    /// Key the window is centred on.
    pub fn window_center(&self) -> i64 {
        self.base.wrapping_add(self.near.len() as i64 / 2)
    }
}

/// An occupied line.
#[derive(Clone, Copy)]
pub struct Line<'a> {
    lines: &'a Lines,
    entry: Id,
}

/// The pieces of a line, sorted by coordinate.
pub struct Listed {
    coords: SmallVec<[i64; 16]>,
    pieces: SmallVec<[u8; 16]>,
}

impl Listed {
    #[inline(always)]
    pub fn slices(&self) -> (&[i64], &[u8]) {
        (&self.coords, &self.pieces)
    }

    #[inline(always)]
    pub fn coords(&self) -> &[i64] {
        &self.coords
    }

    #[inline(always)]
    pub fn pieces(&self) -> &[u8] {
        &self.pieces
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.coords.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }
}

impl Line<'_> {
    /// Nearest pieces above and below `from`, whether or not that is occupied.
    #[inline(always)]
    pub fn neighbors(&self, from: i64) -> (LineEnd, LineEnd) {
        let (up, down) = self.lines.around(self.entry, from);
        (self.lines.end(up), self.lines.end(down))
    }

    /// [`Self::neighbors`] plus the piece beyond each end: (fwd, fwd2, back, back2).
    #[inline]
    pub fn neighbors2(&self, from: i64) -> (LineEnd, LineEnd, LineEnd, LineEnd) {
        let (up, down) = self.lines.around(self.entry, from);
        let l = self.lines;
        // Nobody's neighbours are whatever was last written there.
        let up2 = if up != NONE { l.at(up).up } else { NONE };
        let down2 = if down != NONE { l.at(down).down } else { NONE };
        (l.end(up), l.end(up2), l.end(down), l.end(down2))
    }

    /// Nearest piece in a direction.
    #[inline]
    pub fn find_nearest(&self, from: i64, direction: i64) -> LineEnd {
        let (up, down) = self.lines.around(self.entry, from);
        self.lines.end(if direction > 0 { up } else { down })
    }

    fn lowest(&self) -> Id {
        let mut n = self.entry;
        while self.lines.at(n).down != NONE {
            n = self.lines.at(n).down;
        }
        n
    }

    /// Every piece, by coordinate.
    pub fn iter(&self) -> impl Iterator<Item = (i64, u8)> + '_ {
        let mut n = self.lowest();
        std::iter::from_fn(move || {
            let end = self.lines.end(n);
            n = self.lines.at(n).up;
            end
        })
    }

    pub fn list(&self) -> Listed {
        let mut all = Listed {
            coords: SmallVec::new(),
            pieces: SmallVec::new(),
        };
        for (c, p) in self.iter() {
            all.coords.push(c);
            all.pieces.push(p);
        }
        all
    }

    pub fn len(&self) -> usize {
        self.iter().count()
    }

    pub fn is_empty(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use crate::Engine;
    use crate::moves::{MoveList, SpatialIndices};

    /// Every line of `a` lists what the same line of `b` does, and links and lists agree.
    fn same(a: &SpatialIndices, b: &SpatialIndices, squares: &[(i64, i64)]) {
        for &(x, y) in squares {
            for (p, q, key, at) in [
                (&a.rows, &b.rows, y, x),
                (&a.cols, &b.cols, x, y),
                (&a.diag1, &b.diag1, x - y, x),
                (&a.diag2, &b.diag2, x + y, x),
            ] {
                let all = |l: &super::Lines| -> Vec<_> {
                    l.get(&key)
                        .iter()
                        .flat_map(|l| l.iter().collect::<Vec<_>>())
                        .collect()
                };
                let list = all(p);
                assert_eq!(list, all(q), "line {key} through {x},{y}");
                let Some(line) = p.get(&key) else { continue };
                for probe in at - 3..=at + 3 {
                    let up: Vec<_> = list.iter().copied().filter(|e| e.0 > probe).collect();
                    let down: Vec<_> = list.iter().rev().copied().filter(|e| e.0 < probe).collect();
                    let want = (
                        up.first().copied(),
                        up.get(1).copied(),
                        down.first().copied(),
                        down.get(1).copied(),
                    );
                    assert_eq!(line.neighbors2(probe), want);
                    assert_eq!(line.neighbors(probe), (want.0, want.2));
                }
            }
        }
    }

    #[test]
    fn links_match_a_fresh_board_after_moves_and_undos() {
        for icn in [
            "w 0/100 1 (8|1) P1,2+|P2,2+|P3,2+|P4,2+|P5,2+|P6,2+|P7,2+|P8,2+|p1,7+|p2,7+|p3,7+|p4,7+|p5,7+|p6,7+|p7,7+|p8,7+|R1,1+|R8,1+|r1,8+|r8,8+|N2,1|N7,1|n2,8|n7,8|B3,1|B6,1|b3,8|b6,8|Q4,1|q4,8|K5,1+|k5,8+",
            "w 0/100 1 (8|1) P1,4+|p2,5+|p3,7+|P4,2+|HU-4,1|hu300,8|NR2,-3|nr4,12|RO-2,1|ro9,9|Q400,-200|q-150,30|K5,1+|k5,8+",
        ] {
            let mut game = Engine::from_icn_native(icn, None).game_mut().clone();
            let (mut seed, mut stack) = (7u64, Vec::new());
            let mut list = MoveList::new();
            for step in 0..3000 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let back =
                    stack.len() > 40 || (!stack.is_empty() && (seed >> 40).is_multiple_of(3));
                if !back {
                    game.get_pseudo_legal_moves_into(&mut list);
                }
                if back || list.is_empty() {
                    let Some((m, undo)) = stack.pop() else { break };
                    game.undo_move(&m, undo);
                } else {
                    let m = list[(seed >> 33) as usize % list.len()];
                    let undo = game.make_move(&m);
                    stack.push((m, undo));
                }
                if step % 7 == 0 {
                    let mut squares: Vec<_> = game.board.iter().map(|(x, y, _)| (x, y)).collect();
                    squares.extend([(0, 0), (3, 11), (-90, 200)]);
                    same(
                        &game.spatial_indices,
                        &SpatialIndices::new(&game.board),
                        &squares,
                    );
                }
            }
        }
    }
}
