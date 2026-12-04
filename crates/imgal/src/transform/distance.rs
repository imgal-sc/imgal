//! Distance transform functions.
//!
//! This module provides *n*-dimensional distance transformation functions.

use ndarray::{
    Array, ArrayBase, ArrayView1, ArrayViewMut1, AsArray, Axis, Dimension, Ix1, ViewRepr,
};

use crate::prelude::*;

/// Compute the EDT of an *n*-dimensional image.
///
/// # Description
///
/// Computes the Euclidean Distance Transform (EDT) of an *n*-dimensional image.
///
/// # Arguments
///
/// * `data`: The input *n*-dimensional image.
/// * `anisotropy`: The anisotropy values per axis.
/// * `zero_border`: Indicate whether to consider the edges of the images to be
///   surrounded by zeros.
///
/// # Returns
///
/// * `Array<f32, D>`: The EDT of the input image.
pub fn edt<'a, T, A, B, D>(data: A, anisotropy: B, zero_border: bool) -> Array<f32, D>
where
    A: AsArray<'a, T, D>,
    B: AsArray<'a, f32, Ix1>,
    D: Dimension,
    T: 'a + AsNumeric,
{
    squared_edt(data, anisotropy, zero_border).mapv(|v| v.sqrt())
}

/// Compute the squared EDT of an *n*-dimensional image.
///
/// # Description
///
/// Computes the squared Euclidean Distance Transform (EDT) of an
/// *n*-dimensional image. This function ommits the last square root, making it
/// faster than the `edt` function.
///
/// # Arguments
///
/// * `data`: The input *n*-dimensional image.
/// * `anisotropy`: The anisotropy values per axis.
/// * `zero_border`: Indicate whether to consider the edges of the images to be
///   surrounded by zeros.
///
/// # Returns
///
/// * `Array<f32, D>`:
pub fn squared_edt<'a, T, A, B, D>(data: A, anisotropy: B, zero_border: bool) -> Array<f32, D>
where
    A: AsArray<'a, T, D>,
    B: AsArray<'a, f32, Ix1>,
    D: Dimension,
    T: 'a + AsNumeric,
{
    let data: ArrayBase<ViewRepr<&'a T>, D> = data.into();
    let anisotropy: ArrayBase<ViewRepr<&'a f32>, Ix1> = anisotropy.into();
    let ndim = data.ndim();
    let mut res = Array::<f32, D>::zeros(data.raw_dim());
    // TODO do not allow empty arrays
    // do pass 1, extract squared 1D EDT from axis 0
    res.lanes_mut(Axis(0))
        .into_iter()
        .zip(data.lanes(Axis(0)).into_iter())
        .for_each(|(mut r, d)| {
            initial_edt_sweep(d, &mut r, anisotropy[0], zero_border);
        });
    // now do pass 2 on remaining axes (for 2+ ndims)
    (1..ndim).for_each(|i| {
        res.lanes_mut(Axis(i))
            .into_iter()
            .zip(data.lanes(Axis(i)).into_iter())
            .for_each(|(mut r, d)| {
                find_lower_envelope(d, &mut r, anisotropy[i], zero_border);
            });
    });
    res
}

/// Perform the initial EDT sweep.
///
/// # Description
///
/// This function performs the initial Euclidean Distance Transform sweep (EDT)
/// along 1D views (*i.e.* lanes). The first pass runs from the left to right
/// and evaluates if the current pixel/voxel is background, the same value as
/// the current working label (`temp`) or a different non-zero label. The second
/// pass uses the results from the first pass and runs in reverse, right to
/// left.
///
/// # Arguments
///
/// * `input`: The 1D view of the input image data.
/// * `output`: The 1D mutable view to output array corresponding to `input`'s
///   array position.
/// * `aniso_val`: The anisotropy value for the current axis.
/// * `zero_border`: Indicate whether to consider the edges of the images to be
///   surrounded by zeros.
fn initial_edt_sweep<T>(
    input: ArrayView1<T>,
    output: &mut ArrayViewMut1<f32>,
    aniso_val: f32,
    zero_border: bool,
) where
    T: AsNumeric,
{
    let n = input.len();
    let zero = T::default();
    let mut temp = input[0];
    output[0] = if temp == zero {
        0.0
    } else if zero_border {
        aniso_val
    } else {
        f32::INFINITY
    };
    input.iter().enumerate().skip(1).for_each(|(i, &v)| {
        if v == zero {
            output[i] = 0.0;
        } else if v == temp {
            output[i] = output[i - 1] + aniso_val;
        } else {
            output[i] = aniso_val;
            output[i - 1] = if input[i - 1] != zero { aniso_val } else { 0.0 };
            temp = input[i];
        }
    });
    if zero_border {
        output[n - 1] = if input[n - 1] != zero { aniso_val } else { 0.0 };
    }
    let start = if zero_border { 1 } else { 0 };
    (start..n - 1).rev().for_each(|i| {
        output[i] = output[i].min(output[i + 1] + aniso_val);
    });
    output.iter_mut().for_each(|v| *v *= *v);
}

/// Find the lower envelope.
///
/// # Description
///
/// This function implements the Felzenszwalb and Huttenlocher algorithm to
/// compute the EDT using parabolas to represent each foreground pixel and
/// finding the lower envelope.
///
/// # Arguments
///
/// * `input`: The 1D view of the input image data.
/// * `output`: The 1D mutable view to output array corresponding to `input`'s
///   array position.
/// * `aniso_val`: The anisotropy value for the current axis.
/// * `zero_border`: Indicate whether to consider the edges of the images to be
///   surrounded by zeros.
fn find_lower_envelope<T>(
    input: ArrayView1<T>,
    output: &mut ArrayViewMut1<f32>,
    aniso_val: f32,
    zero_border: bool,
) where
    T: AsNumeric,
{
    let n = input.len();
    let zero = T::default();
    let aniso_sq = (aniso_val as f64) * (aniso_val as f64);
    let mut bounds: Vec<(f64, f64)> = Vec::new();
    let mut bounds_inds: Vec<usize> = Vec::new();
    let mut mins: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < n {
        if input[i] == zero {
            i += 1;
            continue;
        }
        // here we find the start and end bounds of the working label, temp
        let start = i;
        let temp = input[i];
        while i < n && input[i] == temp {
            i += 1;
        }
        let end = i;
        bounds.clear();
        if start > 0 || zero_border {
            let s = (start - 1) as f64;
            bounds.push((s, 0.0));
        }
        (start..end)
            .filter(|&j| output[j].is_finite())
            .for_each(|j| bounds.push((j as f64, output[j] as f64)));
        if end < n || zero_border {
            bounds.push((end as f64, 0.0));
        }
        if bounds.is_empty() {
            continue;
        }
        // begin finding the lower envelop using Felzenszwalb & Huttenlocher approach
        bounds_inds.clear();
        mins.clear();
        bounds_inds.push(0);
        mins.push(f64::NEG_INFINITY);
        (1..bounds.len()).for_each(|j| {
            let (q, fq) = bounds[j];
            let s = loop {
                let k = bounds_inds.len() - 1;
                let (r, fr) = bounds[bounds_inds[k]];
                let s = ((fq + aniso_sq * q * q) - (fr + aniso_sq * r * r))
                    / (2.0 * aniso_sq * (q - r));
                if s <= mins[k] {
                    bounds_inds.pop();
                    mins.pop();
                } else {
                    break s;
                }
            };
            bounds_inds.push(j);
            mins.push(s);
        });
        let mut k = 0;
        (start..end).for_each(|j| {
            let x = j as f64;
            while k + 1 < bounds_inds.len() && mins[k + 1] < x {
                k += 1;
            }
            let (q, f) = bounds[bounds_inds[k]];
            output[j] = (f + aniso_sq * (x - q) * (x - q)) as f32;
        });
    }
}
