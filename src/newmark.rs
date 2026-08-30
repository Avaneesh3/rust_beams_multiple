use nalgebra::{DMatrix, DVector};

pub struct Newmark {
    beta: f64,
    gamma: f64,
    dt: f64,
    keff: DMatrix<f64>,
    lu: nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl Newmark {
    // Average-acceleration Newmark scheme: beta=1/4, gamma=1/2.
    pub fn new(m: &DMatrix<f64>, k: &DMatrix<f64>, dt: f64) -> Self {
        let beta = 0.25;
        let gamma = 0.5;
        let keff = k + m * (1.0 / (beta * dt * dt));
        let lu = keff.clone().lu();
        Self {
            beta,
            gamma,
            dt,
            keff,
            lu,
        }
    }

    pub fn step(
        &self,
        m: &DMatrix<f64>,
        k: &DMatrix<f64>,
        u: &DVector<f64>,
        v: &DVector<f64>,
        a: &DVector<f64>,
        force: &DVector<f64>,
    ) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
        let dt = self.dt;
        let b = self.beta;
        let g = self.gamma;

        let u_pred = u + v * dt + a * (0.5 * dt * dt * (1.0 - 2.0 * b));
        let v_pred = v + a * (1.0 - g) * dt;

        // Keep u_pred because it is needed again below.
        let rhs = force + m * (u_pred.clone() / (b * dt * dt));

        let u_new = self
            .lu
            .solve(&rhs)
            .expect("effective stiffness is singular");

        let a_new = (&u_new - &u_pred) / (b * dt * dt);
        let v_new = v_pred + a_new.clone() * g * dt;

        let _ = k;
        let _ = &self.keff;

        (u_new, v_new, a_new)
    }
}
