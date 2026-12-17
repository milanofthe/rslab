#[cfg(test)]
use crate::dense::matrix::SymmetricMatrix;
use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;
use num_complex::Complex;
use std::path::Path;

/// A sparse symmetric matrix in coordinate (COO) format, as read from a Matrix
/// Market file. Entries are 0-indexed, lower triangle only (i >= j). Generic
/// over the scalar field: [`f64`] (`real symmetric`, PARDISO `mtype 2`) or
/// [`Complex<f64>`] (`complex symmetric`, PARDISO `mtype 6`).
#[derive(Debug, Clone)]
pub struct MtxMatrix<T = f64> {
    pub n: usize,
    pub entries: Vec<(usize, usize, T)>,
}

impl<T: Scalar> MtxMatrix<T> {
    #[cfg(test)]
    pub(crate) fn to_dense(&self) -> SymmetricMatrix<T> {
        let mut mat = SymmetricMatrix::zeros(self.n);
        for &(i, j, v) in &self.entries {
            let prev = mat.get(i, j);
            mat.set(i, j, prev + v);
        }
        mat
    }

    fn build_csc<M>(
        &self,
        build: impl FnOnce(usize, &[usize], &[usize], &[T]) -> Result<M, RslabError>,
    ) -> Result<M, RslabError> {
        let mut rows = Vec::with_capacity(self.entries.len());
        let mut cols = Vec::with_capacity(self.entries.len());
        let mut vals = Vec::with_capacity(self.entries.len());
        for &(r, c, v) in &self.entries {
            rows.push(r);
            cols.push(c);
            vals.push(v);
        }
        build(self.n, &rows, &cols, &vals)
    }

    /// Convert to a CSC sparse matrix (lower triangle).
    pub fn to_csc(&self) -> Result<CscMatrix<T>, RslabError> {
        self.build_csc(CscMatrix::from_triplets)
    }

    /// Convert to a general (full, unsymmetric) CSC matrix, keeping every entry
    /// as given - the form the unsymmetric LU path / a `LinearOperator` uses.
    pub fn to_general_csc(&self) -> Result<GeneralCsc<T>, RslabError> {
        self.build_csc(GeneralCsc::from_triplets)
    }
}

fn read_text(path: &Path) -> Result<String, RslabError> {
    std::fs::read_to_string(path)
        .map_err(|e| RslabError::IoError(format!("{}: {}", path.display(), e)))
}

fn parse_complex_pair(toks: &[&str]) -> Option<Complex<f64>> {
    Some(Complex::new(
        toks[0].parse::<f64>().ok()?,
        toks[1].parse::<f64>().ok()?,
    ))
}

fn parse_usize_field(
    source: &str,
    line_no: usize,
    what: &str,
    tok: &str,
) -> Result<usize, RslabError> {
    tok.parse().map_err(|_| {
        RslabError::IoError(format!(
            "{}: line {}: invalid {} '{}'",
            source,
            line_no + 1,
            what,
            tok
        ))
    })
}

/// Read a **real** symmetric Matrix Market file (`mtype 2`).
///
/// Accepts only `%%MatrixMarket matrix coordinate real symmetric`. Indices are
/// converted from 1-based (MTX) to 0-based; upper-triangle entries are
/// transposed to the lower triangle.
pub fn read_mtx(path: &Path) -> Result<MtxMatrix<f64>, RslabError> {
    let contents = read_text(path)?;
    parse_mtx(&contents, path.to_string_lossy().as_ref())
}

/// Read a **complex** symmetric Matrix Market file (`mtype 6`).
///
/// Accepts `%%MatrixMarket matrix coordinate complex symmetric`. Each data line
/// is `i j re im`. Indices 1-based -> 0-based; upper triangle -> lower triangle.
pub fn read_mtx_complex(path: &Path) -> Result<MtxMatrix<Complex<f64>>, RslabError> {
    let contents = read_text(path)?;
    parse_mtx_complex(&contents, path.to_string_lossy().as_ref())
}

/// A Matrix Market file loaded with its structure tag, values widened to
/// `Complex<f64>` (a real input gets a zero imaginary part). Auto-detected by
/// [`read_mtx_any`] so a heterogeneous corpus (SuiteSparse) routes each matrix to
/// the right solver path.
pub enum MtxLoaded {
    /// `symmetric` file: lower triangle, for the LDL^T path.
    Symmetric(CscMatrix<Complex<f64>>),
    /// `general` file: full pattern, for the LU path.
    General(GeneralCsc<Complex<f64>>),
}

/// Read any `real`/`complex`/`integer` x `symmetric`/`general` Matrix Market
/// coordinate file, widening values to `Complex<f64>`. The header is auto-detected;
/// `pattern`, `hermitian`, and `skew-symmetric` are rejected (not the
/// complex-symmetric / general forms the solvers take).
pub fn read_mtx_any(path: &Path) -> Result<MtxLoaded, RslabError> {
    let contents = read_text(path)?;
    let source = path.to_string_lossy();
    let header = contents.lines().next().unwrap_or("");
    let t: Vec<String> = header
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if t.len() != crate::constants::MTX_BANNER_WORDS
        || t[0] != "%%matrixmarket"
        || t[1] != "matrix"
        || t[2] != "coordinate"
    {
        return Err(RslabError::IoError(format!(
            "{source}: unsupported header '{}'",
            header.trim()
        )));
    }
    let (field, symmetry) = (t[3].clone(), t[4].clone());
    if field != "real" && field != "complex" && field != "integer" {
        return Err(RslabError::IoError(format!(
            "{source}: unsupported field '{field}' (real/complex/integer only)"
        )));
    }
    let is_complex = field == "complex";
    let nvt = if is_complex { 2 } else { 1 };
    let to_c = move |toks: &[&str]| -> Option<Complex<f64>> {
        let re = toks.first()?.parse::<f64>().ok()?;
        let im = if is_complex {
            toks.get(1)?.parse::<f64>().ok()?
        } else {
            0.0
        };
        Some(Complex::new(re, im))
    };
    match symmetry.as_str() {
        "symmetric" => {
            let m = parse_mtx_with(&contents, &source, &field, "symmetric", nvt, to_c)?;
            Ok(MtxLoaded::Symmetric(m.to_csc()?))
        }
        "general" => {
            let m = parse_mtx_with(&contents, &source, &field, "general", nvt, to_c)?;
            Ok(MtxLoaded::General(m.to_general_csc()?))
        }
        other => Err(RslabError::IoError(format!(
            "{source}: unsupported symmetry '{other}' (symmetric/general only)"
        ))),
    }
}

/// Parse a **real** symmetric Matrix Market string (`mtype 2`).
pub fn parse_mtx(contents: &str, source: &str) -> Result<MtxMatrix<f64>, RslabError> {
    parse_mtx_with(contents, source, "real", "symmetric", 1, |toks| {
        toks[0].parse::<f64>().ok()
    })
}

/// Parse a **complex** symmetric Matrix Market string (`mtype 6`). Data lines
/// carry two value tokens, the real and imaginary parts: `i j re im`.
pub fn parse_mtx_complex(
    contents: &str,
    source: &str,
) -> Result<MtxMatrix<Complex<f64>>, RslabError> {
    parse_mtx_with(
        contents,
        source,
        "complex",
        "symmetric",
        2,
        parse_complex_pair,
    )
}

/// Parse a **complex general** Matrix Market string (both triangles stored, e.g.
/// MoM near-field matrices written as `general`). Entries are kept as given
/// (0-indexed, no lower-triangle folding); the caller decides how to treat
/// symmetry (e.g. extract the lower triangle for the symmetric solver, or feed
/// the full pattern to a general LU). Data lines are `i j re im`.
pub fn parse_mtx_complex_general(
    contents: &str,
    source: &str,
) -> Result<MtxMatrix<Complex<f64>>, RslabError> {
    parse_mtx_with(
        contents,
        source,
        "complex",
        "general",
        2,
        parse_complex_pair,
    )
}

/// `a` as a Matrix Market `coordinate general` file: `real` or `complex` by
/// the scalar field, 1-based indices, values in round-trip exponent form
/// (the format [`read_mtx_any`] reads back).
pub fn format_mtx<T: Scalar>(a: &GeneralCsc<T>) -> String {
    format_coordinate(a.n, &a.col_ptr, &a.row_idx, &a.values, "general")
}

/// The lower triangle `a` as a Matrix Market `coordinate symmetric` file (see
/// [`format_mtx`]).
pub fn format_mtx_symmetric<T: Scalar>(a: &CscMatrix<T>) -> String {
    format_coordinate(a.n, &a.col_ptr, &a.row_idx, &a.values, "symmetric")
}

/// The vector `v` as a Matrix Market `array general` file with one column
/// (a right-hand side), values as in [`format_mtx`].
pub fn format_mtx_array<T: Scalar>(v: &[T]) -> String {
    let mut out = format!(
        "%%MatrixMarket matrix array {} general\n{} 1\n",
        field_of::<T>(),
        v.len()
    );
    for &x in v {
        push_value(&mut out, x);
        out.push('\n');
    }
    out
}

/// Write [`format_mtx`] of `a` to `path`.
pub fn write_mtx<T: Scalar>(path: &Path, a: &GeneralCsc<T>) -> Result<(), RslabError> {
    write_text(path, format_mtx(a))
}

/// Write [`format_mtx_symmetric`] of `a` to `path`.
pub fn write_mtx_symmetric<T: Scalar>(path: &Path, a: &CscMatrix<T>) -> Result<(), RslabError> {
    write_text(path, format_mtx_symmetric(a))
}

/// Write [`format_mtx_array`] of `v` to `path`.
pub fn write_mtx_array<T: Scalar>(path: &Path, v: &[T]) -> Result<(), RslabError> {
    write_text(path, format_mtx_array(v))
}

fn write_text(path: &Path, text: String) -> Result<(), RslabError> {
    std::fs::write(path, text)
        .map_err(|e| RslabError::IoError(format!("{}: {}", path.display(), e)))
}

fn field_of<T: Scalar>() -> &'static str {
    if T::COMPLEX {
        "complex"
    } else {
        "real"
    }
}

fn push_value<T: Scalar>(out: &mut String, x: T) {
    use std::fmt::Write;
    let _ = if T::COMPLEX {
        write!(out, "{:e} {:e}", x.real(), x.imag())
    } else {
        write!(out, "{:e}", x.real())
    };
}

fn format_coordinate<T: Scalar>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
    symmetry: &str,
) -> String {
    use std::fmt::Write;
    let mut out = format!(
        "%%MatrixMarket matrix coordinate {} {symmetry}\n{n} {n} {}\n",
        field_of::<T>(),
        row_idx.len()
    );
    for j in 0..n {
        for p in col_ptr[j]..col_ptr[j + 1] {
            let _ = write!(out, "{} {} ", row_idx[p] + 1, j + 1);
            push_value(&mut out, values[p]);
            out.push('\n');
        }
    }
    out
}

fn parse_mtx_with<T: Scalar>(
    contents: &str,
    source: &str,
    field: &str,
    symmetry: &str,
    n_value_tokens: usize,
    parse_val: impl Fn(&[&str]) -> Option<T>,
) -> Result<MtxMatrix<T>, RslabError> {
    let fold_to_lower = symmetry == "symmetric";
    let mut lines = contents.lines().enumerate();

    let (_, header) = lines
        .next()
        .ok_or_else(|| RslabError::IoError(format!("{}: empty file", source)))?;
    // https://math.nist.gov/MatrixMarket/formats.html
    let banner: [&str; 5] = ["%%matrixmarket", "matrix", "coordinate", field, symmetry];
    let mut header_tokens = header.split_whitespace();
    let banner_ok = banner.iter().all(|expected| {
        header_tokens
            .next()
            .is_some_and(|tok| tok.eq_ignore_ascii_case(expected))
    }) && header_tokens.next().is_none();
    if !banner_ok {
        return Err(RslabError::IoError(format!(
            "{}: unsupported header '{}' (expected: %%MatrixMarket matrix coordinate {} {})",
            source,
            header.trim(),
            field,
            symmetry
        )));
    }

    let mut size_line: Option<(usize, String)> = None;
    for (line_no, line) in &mut lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        size_line = Some((line_no, trimmed.to_string()));
        break;
    }

    let (size_line_no, size_text) =
        size_line.ok_or_else(|| RslabError::IoError(format!("{}: missing size line", source)))?;

    let parts: Vec<&str> = size_text.split_whitespace().collect();
    if parts.len() != crate::constants::MTX_SIZE_FIELDS {
        return Err(RslabError::IoError(format!(
            "{}: line {}: expected 'rows cols nnz', got '{}'",
            source,
            size_line_no + 1,
            size_text
        )));
    }
    let rows = parse_usize_field(source, size_line_no, "row count", parts[0])?;
    let cols = parse_usize_field(source, size_line_no, "col count", parts[1])?;
    let nnz = parse_usize_field(source, size_line_no, "nnz", parts[2])?;

    if rows != cols {
        return Err(RslabError::IoError(format!(
            "{}: symmetric matrix must be square, got {}x{}",
            source, rows, cols
        )));
    }
    let n = rows;

    // https://github.com/milanofthe/rslab/issues/292
    let mut entries = Vec::with_capacity(nnz.min(contents.len()));
    for (line_no, line) in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let expected_tokens = 2 + n_value_tokens;
        if parts.len() != expected_tokens {
            return Err(RslabError::IoError(format!(
                "{}: line {}: expected 'i j {}', got '{}'",
                source,
                line_no + 1,
                if n_value_tokens == 2 {
                    "re im"
                } else {
                    "value"
                },
                trimmed
            )));
        }
        let i = parse_usize_field(source, line_no, "row index", parts[0])?;
        let j = parse_usize_field(source, line_no, "col index", parts[1])?;
        let v: T = parse_val(&parts[2..]).ok_or_else(|| {
            RslabError::IoError(format!(
                "{}: line {}: invalid value '{}'",
                source,
                line_no + 1,
                parts[2..].join(" ")
            ))
        })?;
        if !v.is_finite() {
            return Err(RslabError::IoError(format!(
                "{}: line {}: non-finite value '{}'",
                source,
                line_no + 1,
                parts[2..].join(" ")
            )));
        }

        if i == 0 || j == 0 || i > n || j > n {
            return Err(RslabError::IoError(format!(
                "{}: line {}: index ({}, {}) out of bounds for {}x{} matrix",
                source,
                line_no + 1,
                i,
                j,
                n,
                n
            )));
        }

        let (i0, j0) = (i - 1, j - 1);
        if fold_to_lower && i0 < j0 {
            entries.push((j0, i0, v));
        } else {
            entries.push((i0, j0, v));
        }
    }

    if entries.len() != nnz {
        return Err(RslabError::IoError(format!(
            "{}: declared nnz {} does not match the {} entries in the file",
            source,
            nnz,
            entries.len()
        )));
    }

    Ok(MtxMatrix { n, entries })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_matrices_read_back() {
        let g =
            GeneralCsc::from_triplets(3, &[0, 2, 1, 0], &[0, 0, 1, 2], &[1.5, -2.0, 1e-300, 3.25])
                .unwrap();
        let path = std::env::temp_dir().join(format!("rslab_write_{}.mtx", std::process::id()));
        write_mtx(&path, &g).unwrap();
        let back = read_mtx_any(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let MtxLoaded::General(b) = back else {
            panic!("general file read as symmetric");
        };
        assert_eq!((b.col_ptr, b.row_idx), (g.col_ptr, g.row_idx));
        assert!(b
            .values
            .iter()
            .zip(&g.values)
            .all(|(x, &y)| x.re == y && x.im == 0.0));

        let c = Complex::new;
        let s = CscMatrix::from_triplets(
            2,
            &[0, 1, 1],
            &[0, 0, 1],
            &[c(1.0, 0.5), c(-0.1, 2.0), c(3.0, 0.0)],
        )
        .unwrap();
        let back = parse_mtx_complex(&format_mtx_symmetric(&s), "mem")
            .unwrap()
            .to_csc()
            .unwrap();
        assert_eq!(back.values, s.values);
        assert_eq!(
            format_mtx_array(&[1.0f64, -0.5]),
            "%%MatrixMarket matrix array real general\n2 1\n1e0\n-5e-1\n"
        );
    }

    #[test]
    fn real_mtx_parsing_and_normalization() {
        let hdr = "%%MatrixMarket matrix coordinate real symmetric\n";

        let m = parse_mtx(
            &format!("{hdr}3 3 4\n1 1 2.0\n2 1 -1.0\n2 2 3.0\n3 3 1.5\n"),
            "test",
        )
        .unwrap();
        let d = m.to_dense();
        assert_eq!(
            (
                m.n,
                m.entries.len(),
                d.get(0, 0),
                d.get(1, 0),
                d.get(0, 1),
                d.get(1, 1),
                d.get(2, 2),
                d.get(2, 0)
            ),
            (3, 4, 2.0, -1.0, -1.0, 3.0, 1.5, 0.0)
        );

        let dup = parse_mtx(&format!("{hdr}2 2 3\n1 1 2.0\n1 1 1.0\n2 2 5.0\n"), "test").unwrap();
        assert_eq!(
            (dup.to_dense().get(0, 0), dup.to_dense().get(1, 1)),
            (3.0, 5.0)
        );
        let csc = dup.to_csc().unwrap();
        assert_eq!(csc.values[csc.col_ptr[0]], 3.0);

        assert_eq!(
            parse_mtx(
                "%%MatrixMarket   matrix    coordinate real   symmetric\n2 2 2\n1 1 4.0\n2 2 5.0\n",
                "t"
            )
            .unwrap()
            .entries
            .len(),
            2
        );
        assert_eq!(
            parse_mtx(
                "%%MatrixMarket\tmatrix\tcoordinate\treal\tsymmetric\n2 2 1\n1 1 7.0\n",
                "t"
            )
            .unwrap()
            .entries
            .len(),
            1
        );
        assert_eq!(
            parse_mtx(&format!("{hdr}% comment\n2 2 1\n1 1 5.0\n"), "t")
                .unwrap()
                .entries[0],
            (0, 0, 5.0)
        );
        assert_eq!(
            parse_mtx(&format!("{hdr}2 2 1\n1 2 7.0\n"), "t")
                .unwrap()
                .entries[0],
            (1, 0, 7.0)
        );
        let sci = ["1.23456789012345678e+02", "-9.87654321098765432e-03"];
        let ms = parse_mtx(
            &format!("{hdr}2 2 2\n1 1 {}\n2 1 {}\n", sci[0], sci[1]),
            "t",
        )
        .unwrap();
        assert!(ms
            .entries
            .iter()
            .zip(sci)
            .all(|(e, s)| e.2 == s.parse::<f64>().unwrap()));
        let empty = parse_mtx(&format!("{hdr}3 3 0\n"), "t").unwrap();
        assert_eq!(
            (empty.n, empty.entries.len(), empty.to_dense().get(1, 2)),
            (3, 0, 0.0)
        );
        let neg = parse_mtx(&format!("{hdr}2 2 3\n1 1 -1.0\n2 1 -0.0\n2 2 -3.5\n"), "t").unwrap();
        assert_eq!(
            (neg.to_dense().get(0, 0), neg.to_dense().get(1, 1)),
            (-1.0, -3.5)
        );
    }

    #[test]
    fn complex_mtx_parsing_and_solver_round_trip() {
        let mtx = "%%MatrixMarket matrix coordinate complex symmetric\n3 3 5\n1 1 4.0 1.0\n1 2 -1.0 0.2\n2 2 4.0 1.0\n3 2 -1.0 0.2\n3 3 4.0 1.0\n";
        let m = parse_mtx_complex(mtx, "test").unwrap();
        let d = m.to_dense();
        assert_eq!(
            (d.get(1, 0), d.get(0, 1)),
            (Complex::new(-1.0, 0.2), Complex::new(-1.0, 0.2))
        );
        let a = m.to_csc().unwrap();
        let b = vec![
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 1.0),
            Complex::new(-1.0, 0.5),
        ];
        let x = crate::LdltSolver::factor(&a, &crate::Settings::default())
            .unwrap()
            .solve(&b)
            .unwrap();
        assert!(
            crate::test_residual::backward_error(&a, &x, &b)
                <= crate::test_constants::solve_backward_error(3, crate::test_constants::UC64)
        );
    }

    #[test]
    fn invalid_mtx_inputs_are_rejected() {
        let hdr = "%%MatrixMarket matrix coordinate real symmetric\n";
        for (input, expect) in [
            (
                format!("{hdr}3 3 100000000000000000\n1 1 2.0\n2 1 -1.0\n"),
                "declared nnz",
            ),
            (format!("{hdr}3 3 4\n1 1 2.0\n2 2 3.0\n"), "declared nnz"),
            (format!("{hdr}2 2 1\n1 1 nan\n"), "non-finite"),
            (format!("{hdr}2 2 1\n1 1 inf\n"), "non-finite"),
            (
                "%%MatrixMarket matrix coordinate real general\n2 2 1\n1 1 1.0\n".into(),
                "unsupported header",
            ),
            (
                "%%MatrixMarket matrix coordinate complex symmetric\n2 2 1\n1 1 1.0 0.0\n".into(),
                "unsupported header",
            ),
            (
                "%%MatrixMarket matrix array real symmetric\n2 2\n1.0\n2.0\n3.0\n".into(),
                "unsupported header",
            ),
            (format!("{hdr}3 4 1\n1 1 1.0\n"), "square"),
            (format!("{hdr}2 2 1\n3 1 1.0\n"), "out of bounds"),
        ] {
            let msg = format!("{}", parse_mtx(&input, "test").unwrap_err());
            assert!(msg.contains(expect), "expected {expect:?}, got {msg:?}");
        }

        let chdr = "%%MatrixMarket matrix coordinate complex symmetric\n";
        for (input, expect) in [
            (format!("{hdr}2 2 1\n1 1 1.0\n"), "unsupported header"),
            (format!("{chdr}2 2 1\n1 1 1.0\n"), "expected 'i j re im'"),
            (format!("{chdr}2 2 1\n1 1 1.0 nan\n"), "non-finite"),
        ] {
            let msg = format!("{}", parse_mtx_complex(&input, "test").unwrap_err());
            assert!(msg.contains(expect), "expected {expect:?}, got {msg:?}");
        }
    }
}
