use nalgebra::DMatrix;

#[derive(Clone, Copy, Debug)]
pub struct BeamProperties {
    pub young: f64,
    pub inertia: f64,
    pub density: f64,
    pub area: f64,
}

impl Default for BeamProperties {
    fn default() -> Self {
        Self {
            young: 2.1e11,
            inertia: 1.0e-6,
            density: 0.78,
            area: 1.0e-4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BeamElement {
    pub start: usize,
    pub end: usize,
    pub length: f64,
    pub angle: f64,
    pub properties: BeamProperties,
}

impl BeamElement {
    pub fn new(
        start: usize,
        end: usize,
        length: f64,
        angle: f64,
        properties: BeamProperties,
    ) -> Self {
        Self {
            start,
            end,
            length,
            angle,
            properties,
        }
    }

    // Local DOF order:
    // [u1, v1, theta1, u2, v2, theta2]
    // u = axial displacement, v = transverse displacement.
    pub fn local_stiffness(&self) -> DMatrix<f64> {
        let l = self.length;
        let ea = self.properties.young * self.properties.area;
        let ei = self.properties.young * self.properties.inertia;

        let a = ea / l;
        let b = 12.0 * ei / l.powi(3);
        let c = 6.0 * ei / l.powi(2);
        let d = 4.0 * ei / l;
        let e = 2.0 * ei / l;

        DMatrix::from_row_slice(
            6,
            6,
            &[
                a, 0.0, 0.0, -a, 0.0, 0.0,
                0.0, b, c, 0.0, -b, c,
                0.0, c, d, 0.0, -c, e,
                -a, 0.0, 0.0, a, 0.0, 0.0,
                0.0, -b, -c, 0.0, b, -c,
                0.0, c, e, 0.0, -c, d,
            ],
        )
    }

    // Consistent translational mass matrix for the 2D Euler-Bernoulli frame.
    // The density is interpreted as mass per unit length.
    pub fn local_mass(&self) -> DMatrix<f64> {
        let l = self.length;
        let mu = self.properties.density;

        let axial = mu * l / 6.0;
        let bending = mu * l / 420.0;

        let mut m = DMatrix::<f64>::zeros(6, 6);

        // Axial u-u terms.
        m[(0, 0)] += 2.0 * axial;
        m[(0, 3)] += axial;
        m[(3, 0)] += axial;
        m[(3, 3)] += 2.0 * axial;

        // Bending v-theta terms.
        let mb = [
            [156.0, 22.0 * l, 54.0, -13.0 * l],
            [22.0 * l, 4.0 * l * l, 13.0 * l, -3.0 * l * l],
            [54.0, 13.0 * l, 156.0, -22.0 * l],
            [-13.0 * l, -3.0 * l * l, -22.0 * l, 4.0 * l * l],
        ];
        let map = [1usize, 2, 4, 5];
        for i in 0..4 {
            for j in 0..4 {
                m[(map[i], map[j])] += bending * mb[i][j];
            }
        }

        m
    }

    // Maps local [u1,v1,t1,u2,v2,t2] to global [ux1,uy1,t1,ux2,uy2,t2].
    pub fn transformation(&self) -> DMatrix<f64> {
        let c = self.angle.cos();
        let s = self.angle.sin();

        DMatrix::from_row_slice(
            6,
            6,
            &[
                c, s, 0.0, 0.0, 0.0, 0.0,
                -s, c, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, c, s, 0.0,
                0.0, 0.0, 0.0, -s, c, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        )
    }

    pub fn global_stiffness(&self) -> DMatrix<f64> {
        let t = self.transformation();
        t.transpose() * self.local_stiffness() * t
    }

    pub fn global_mass(&self) -> DMatrix<f64> {
        let t = self.transformation();
        t.transpose() * self.local_mass() * t
    }

    // Local displacement [u,v,theta] at a point 0 <= s <= 1.
    pub fn local_displacement(&self, global_u: &[f64], s: f64) -> (f64, f64, f64) {
        let t = self.transformation();
        let global = DMatrix::from_column_slice(6, 1, global_u);
        let local = &t * global;

        let h = self.length;
        let n = [
            1.0 - 3.0 * s * s + 2.0 * s * s * s,
            h * (s - 2.0 * s * s + s * s * s),
            3.0 * s * s - 2.0 * s * s * s,
            h * (-s * s + s * s * s),
        ];
        let axial_n = [1.0 - s, s];

        let u = axial_n[0] * local[(0, 0)] + axial_n[1] * local[(3, 0)];
        let v = n[0] * local[(1, 0)]
            + n[1] * local[(2, 0)]
            + n[2] * local[(4, 0)]
            + n[3] * local[(5, 0)];

        // Rotation theta(s) is the derivative of v(s).
        let dn = [
            (-6.0 * s + 6.0 * s * s) / h,
            1.0 - 4.0 * s + 3.0 * s * s,
            (6.0 * s - 6.0 * s * s) / h,
            -2.0 * s + 3.0 * s * s,
        ];
        let theta = dn[0] * local[(1, 0)]
            + dn[1] * local[(2, 0)]
            + dn[2] * local[(4, 0)]
            + dn[3] * local[(5, 0)];

        (u, v, theta)
    }

    // Return the deformed global point for a local undeformed coordinate s.
    pub fn deformed_point(&self, x0: f64, y0: f64, global_u: &[f64], s: f64, scale: f64) -> (f32, f32) {
        let (u, v, _) = self.local_displacement(global_u, s);
        let c = self.angle.cos();
        let sn = self.angle.sin();
        let dx = c * u - sn * v;
        let dy = sn * u + c * v;
        ((x0 + scale * dx) as f32, (y0 + scale * dy) as f32)
    }
}
