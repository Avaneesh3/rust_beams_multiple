use nalgebra::{DMatrix, DVector};

#[derive(Clone, Copy, Debug)]
pub struct BeamParams {
    pub length: f64,
    pub elements: usize,
    pub young: f64,
    pub inertia: f64,
    pub density: f64,
    pub load: f64,
}

impl Default for BeamParams {
    fn default() -> Self {
        Self {
            length: 10.0,
            elements: 20,
            young: 2.1e11,
            inertia: 1.0e-6,
            density: 0.78,
            load: -1.0e3,
        }
    }
}

pub fn ndofs(elements: usize) -> usize {
    2 * (elements + 1)
}

// Cubic Hermite shape functions for one Euler-Bernoulli beam element.
// Local coordinate s = (x-x_i)/h, 0 <= s <= 1.
// DOFs are [w_i, theta_i, w_j, theta_j].
pub fn shape(s: f64, h: f64) -> [f64; 4] {
    [
        1.0 - 3.0 * s * s + 2.0 * s * s * s,
        h * (s - 2.0 * s * s + s * s * s),
        3.0 * s * s - 2.0 * s * s * s,
        h * (-s * s + s * s * s),
    ]
}

pub fn shape_d1(s: f64, h: f64) -> [f64; 4] {
    [
        (-6.0 * s + 6.0 * s * s) / h,
        1.0 - 4.0 * s + 3.0 * s * s,
        (6.0 * s - 6.0 * s * s) / h,
        -2.0 * s + 3.0 * s * s,
    ]
}

pub fn shape_d2(s: f64, h: f64) -> [f64; 4] {
    [
        (-6.0 + 12.0 * s) / (h * h),
        (-4.0 + 6.0 * s) / h,
        (6.0 - 12.0 * s) / (h * h),
        (-2.0 + 6.0 * s) / h,
    ]
}

fn gauss_3() -> [(f64, f64); 3] {
    let a = (3.0_f64 / 5.0).sqrt();
    [(-a, 5.0 / 9.0), (0.0, 8.0 / 9.0), (a, 5.0 / 9.0)]
}

fn map_gauss(xi: f64) -> f64 {
    0.5 * (xi + 1.0)
}

pub fn assemble(params: &BeamParams) -> (DMatrix<f64>, DMatrix<f64>, DVector<f64>) {
    let n = params.elements;
    let nd = ndofs(n);
    let h = params.length / n as f64;

    let mut k = DMatrix::<f64>::zeros(nd, nd);
    let mut m = DMatrix::<f64>::zeros(nd, nd);
    let mut f = DVector::<f64>::zeros(nd);

    for e in 0..n {
        let base = 2 * e;
        for (xi, weight) in gauss_3() {
            let s = map_gauss(xi);
            let jac = h * 0.5;
            let nshape = shape(s, h);
            let d2 = shape_d2(s, h);
            let wgt = weight * jac;

            for a in 0..4 {
                let ia = base + a;
                f[ia] += params.load * nshape[a] * wgt;

                for b in 0..4 {
                    let ib = base + b;
                    k[(ia, ib)] += params.young * params.inertia * d2[a] * d2[b] * wgt;
                    m[(ia, ib)] += params.density * nshape[a] * nshape[b] * wgt;
                }
            }
        }
    }

    (k, m, f)
}

// Removes the two left-end DOFs: w(0)=0 and w'(0)=0.
// This is the clamped cantilever used in the project.
pub fn reduce_left_clamped(
    k: &DMatrix<f64>,
    m: &DMatrix<f64>,
    f: &DVector<f64>,
) -> (DMatrix<f64>, DMatrix<f64>, DVector<f64>, Vec<usize>) {
    let free: Vec<usize> = (2..k.nrows()).collect();
    let n = free.len();

    let mut kr = DMatrix::<f64>::zeros(n, n);
    let mut mr = DMatrix::<f64>::zeros(n, n);
    let mut fr = DVector::<f64>::zeros(n);

    for (i, &gi) in free.iter().enumerate() {
        fr[i] = f[gi];
        for (j, &gj) in free.iter().enumerate() {
            kr[(i, j)] = k[(gi, gj)];
            mr[(i, j)] = m[(gi, gj)];
        }
    }
    (kr, mr, fr, free)
}

pub fn expand_free(reduced: &DVector<f64>, free: &[usize], total: usize) -> DVector<f64> {
    let mut full = DVector::<f64>::zeros(total);
    for (i, &gi) in free.iter().enumerate() {
        full[gi] = reduced[i];
    }
    full
}

pub fn evaluate(u: &DVector<f64>, length: f64, elements: usize, x: f64) -> f64 {
    let xx = x.clamp(0.0, length);
    if xx >= length {
        let e = elements - 1;
        let h = length / elements as f64;
        let s = 1.0;
        let n = shape(s, h);
        let b = 2 * e;
        return n[0] * u[b] + n[1] * u[b + 1] + n[2] * u[b + 2] + n[3] * u[b + 3];
    }

    let h = length / elements as f64;
    let e = ((xx / h).floor() as usize).min(elements - 1);
    let s = (xx - e as f64 * h) / h;
    let n = shape(s, h);
    let b = 2 * e;
    n[0] * u[b] + n[1] * u[b + 1] + n[2] * u[b + 2] + n[3] * u[b + 3]
}

pub fn first_mode(k: &DMatrix<f64>, m: &DMatrix<f64>) -> DVector<f64> {
    // Inverse iteration on K x = lambda M x.
    // K^{-1} M has the largest eigenvalue for the lowest-frequency mode.
    let lu = k.clone().lu();
    let mut x = DVector::<f64>::from_element(k.nrows(), 1.0);
    for i in 0..x.len() {
        x[i] += 0.17 * i as f64;
    }

    for _ in 0..80 {
        let y = lu.solve(&(m * &x)).expect("singular stiffness matrix");
        let norm = (y.dot(&(m * &y))).sqrt();
        x = y / norm;
    }

    // Make the tip displacement positive for a predictable animation.
    if x[x.len() - 2] < 0.0 {
        x = -x;
    }
    x
}

pub fn natural_frequency(k: &DMatrix<f64>, m: &DMatrix<f64>, mode: &DVector<f64>) -> f64 {
    let num = mode.dot(&(k * mode));
    let den = mode.dot(&(m * mode));
    (num / den).sqrt() / (2.0 * std::f64::consts::PI)
}
