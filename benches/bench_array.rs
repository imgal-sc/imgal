use std::sync::atomic::AtomicU32;

use criterion::{Criterion, criterion_group, criterion_main};
use ndarray::Array3;

use imgal::constants::RNG_SEED;
use imgal::prelude::*;
use imgal::simulation::rng::Pcg;

fn bench_imgarray_atomic(c: &mut Criterion) {
    let mut rng = Pcg::new(RNG_SEED);
    let mut arr = ImgArray::<AtomicU32>::zeros(vec![512, 512, 512], None);
    c.bench_function("ImgArray (atomic)", |b| {
        b.iter(|| {
            arr.iter_mut().for_each(|v| *v = rng.next_u32().into());
        });
    });
}

fn bench_ndarray_atomic(c: &mut Criterion) {
    let mut rng = Pcg::new(RNG_SEED);
    let mut arr = Array3::from_shape_simple_fn((512, 512, 512), || AtomicU32::new(0));
    c.bench_function("ndarray (atomic)", |b| {
        b.iter(|| {
            arr.iter_mut().for_each(|v| *v = rng.next_u32().into());
        });
    });
}
criterion_group!(benches, bench_imgarray_atomic, bench_ndarray_atomic);
criterion_main!(benches);
