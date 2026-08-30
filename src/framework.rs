use crate::beam::{BeamElement, BeamProperties};
use nalgebra::{DMatrix, DVector};

pub const DOFS_PER_NODE: usize = 3;

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub x: f64,
    pub y: f64,
}

pub struct Framework {
    pub nodes: Vec<Node>,
    pub beams: Vec<BeamElement>,
    pub stiffness: DMatrix<f64>,
    pub mass: DMatrix<f64>,
    pub load: DVector<f64>,
}

impl Framework {
    pub fn chain(lengths: &[f64], angles: &[f64], properties: BeamProperties) -> Self {
        assert_eq!(lengths.len(), angles.len());
        assert!(!lengths.is_empty());

        let mut nodes = Vec::with_capacity(lengths.len() + 1);
        nodes.push(Node { x: 0.0, y: 0.0 });

        for i in 0..lengths.len() {
            let previous = nodes[i];
            nodes.push(Node {
                x: previous.x + lengths[i] * angles[i].cos(),
                y: previous.y + lengths[i] * angles[i].sin(),
            });
        }

        let beams = lengths
            .iter()
            .zip(angles.iter())
            .enumerate()
            .map(|(i, (&length, &angle))| {
                BeamElement::new(i, i + 1, length, angle, properties)
            })
            .collect::<Vec<_>>();

        let mut framework = Self {
            nodes,
            beams,
            stiffness: DMatrix::zeros(0, 0),
            mass: DMatrix::zeros(0, 0),
            load: DVector::zeros(0),
        };
        framework.assemble();
        framework
    }

    pub fn ndofs(&self) -> usize {
        DOFS_PER_NODE * self.nodes.len()
    }

    pub fn assemble(&mut self) {
        let nd = self.ndofs();
        self.stiffness = DMatrix::<f64>::zeros(nd, nd);
        self.mass = DMatrix::<f64>::zeros(nd, nd);
        self.load = DVector::<f64>::zeros(nd);

        for beam in &self.beams {
            let kg = beam.global_stiffness();
            let mg = beam.global_mass();
            let ids = self.element_dofs(beam);

            for i in 0..6 {
                for j in 0..6 {
                    self.stiffness[(ids[i], ids[j])] += kg[(i, j)];
                    self.mass[(ids[i], ids[j])] += mg[(i, j)];
                }
            }
        }
    }

    fn element_dofs(&self, beam: &BeamElement) -> [usize; 6] {
        [
            DOFS_PER_NODE * beam.start,
            DOFS_PER_NODE * beam.start + 1,
            DOFS_PER_NODE * beam.start + 2,
            DOFS_PER_NODE * beam.end,
            DOFS_PER_NODE * beam.end + 1,
            DOFS_PER_NODE * beam.end + 2,
        ]
    }

    // Clamp node 0: ux(0)=uy(0)=theta(0)=0.
    pub fn reduce_clamped(&self) -> (DMatrix<f64>, DMatrix<f64>, DVector<f64>, Vec<usize>) {
        let free: Vec<usize> = (DOFS_PER_NODE..self.ndofs()).collect();
        let n = free.len();
        let mut k = DMatrix::<f64>::zeros(n, n);
        let mut m = DMatrix::<f64>::zeros(n, n);
        let mut f = DVector::<f64>::zeros(n);

        for (i, &gi) in free.iter().enumerate() {
            f[i] = self.load[gi];
            for (j, &gj) in free.iter().enumerate() {
                k[(i, j)] = self.stiffness[(gi, gj)];
                m[(i, j)] = self.mass[(gi, gj)];
            }
        }
        (k, m, f, free)
    }

    pub fn expand_free(reduced: &DVector<f64>, free: &[usize], total: usize) -> DVector<f64> {
        let mut full = DVector::<f64>::zeros(total);
        for (i, &gi) in free.iter().enumerate() {
            full[gi] = reduced[i];
        }
        full
    }

    pub fn element_global_dofs(&self, beam: &BeamElement) -> [usize; 6] {
        self.element_dofs(beam)
    }
}

pub fn first_mode(k: &DMatrix<f64>, m: &DMatrix<f64>) -> DVector<f64> {
    let lu = k.clone().lu();
    let mut x = DVector::<f64>::from_element(k.nrows(), 1.0);
    for i in 0..x.len() {
        x[i] += 0.17 * i as f64;
    }

    for _ in 0..120 {
        let y = lu.solve(&(m * &x)).expect("singular stiffness matrix");
        let norm = (y.dot(&(m * &y))).sqrt();
        x = y / norm;
    }

    // Make the first free transverse displacement positive when possible.
    let tip_y = x[x.len() - 2];
    if tip_y < 0.0 {
        x = -x;
    }
    x
}

pub fn natural_frequency(k: &DMatrix<f64>, m: &DMatrix<f64>, mode: &DVector<f64>) -> f64 {
    let num = mode.dot(&(k * mode));
    let den = mode.dot(&(m * mode));
    (num / den).sqrt() / (2.0 * std::f64::consts::PI)
}
