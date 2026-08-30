mod beam;
mod framework;
mod newmark;

use beam::BeamProperties;
use framework::{first_mode, natural_frequency, Framework};
use macroquad::prelude::*;
use nalgebra::DVector;
use newmark::Newmark;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Static,
    Dynamic,
}

struct App {
    framework: Framework,
    mode: Mode,
    paused: bool,
    time: f64,
    amplitude: f64,
    static_u: DVector<f64>,
    dynamic_u: DVector<f64>,
    dynamic_v: DVector<f64>,
    dynamic_a: DVector<f64>,
    mode_shape: DVector<f64>,
    frequency: f64,
    free: Vec<usize>,
    solver: Newmark,
}

fn solve_static(framework: &Framework) -> (DVector<f64>, Vec<usize>) {
    let (k, _m, f, free) = framework.reduce_clamped();
    let ur = k
        .lu()
        .solve(&f)
        .expect("static stiffness matrix is singular");
    (Framework::expand_free(&ur, &free, framework.ndofs()), free)
}

fn build_app(framework: Framework) -> App {
    let (k, m, f, free) = framework.reduce_clamped();
    let ur_static = k.clone().lu().solve(&f).expect("static solve failed");
    let static_u = Framework::expand_free(&ur_static, &free, framework.ndofs());

    let mode_r = first_mode(&k, &m);
    let frequency = natural_frequency(&k, &m, &mode_r);
    let mode_shape = Framework::expand_free(&mode_r, &free, framework.ndofs());

    let amplitude = 0.15;

    // Normalize the eigenvector so that the largest translational
    // displacement is exactly `amplitude`.
    let max_translation = mode_r
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 3 != 2)
        .map(|(_, value)| value.abs())
        .fold(0.0_f64, f64::max);

    let normalized_mode = mode_r.clone() / max_translation;

    let dynamic_u_r = normalized_mode * amplitude;
    let dynamic_u = Framework::expand_free(&dynamic_u_r, &free, framework.ndofs());
    let dynamic_v = DVector::zeros(framework.ndofs());
    let dynamic_a_r = m
        .clone()
        .lu()
        .solve(&(-&k * &dynamic_u_r))
        .expect("mass matrix solve failed");
    let dynamic_a = Framework::expand_free(&dynamic_a_r, &free, framework.ndofs());

    let solver = Newmark::new(&m, &k, 0.001);

    App {
        framework,
        mode: Mode::Dynamic,
        paused: false,
        time: 0.0,
        amplitude,
        static_u,
        dynamic_u,
        dynamic_v,
        dynamic_a,
        mode_shape,
        frequency,
        free,
        solver,
    }
}

fn reset_dynamic(app: &mut App) {
    let (k, m, _f, free) = app.framework.reduce_clamped();
    let mode_r = first_mode(&k, &m);
    app.frequency = natural_frequency(&k, &m, &mode_r);
    app.mode_shape = Framework::expand_free(&mode_r, &free, app.framework.ndofs());
    app.free = free.clone();

    let max_translation = mode_r
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 3 != 2)
        .map(|(_, value)| value.abs())
        .fold(0.0_f64, f64::max);

    let normalized_mode = mode_r / max_translation;

    let dynamic_u_r = normalized_mode * app.amplitude;
    app.dynamic_u = Framework::expand_free(&dynamic_u_r, &free, app.framework.ndofs());
    app.dynamic_v = DVector::zeros(app.framework.ndofs());

    let a_r = m
        .clone()
        .lu()
        .solve(&(-&k * &dynamic_u_r))
        .expect("mass matrix solve failed");
    app.dynamic_a = Framework::expand_free(&a_r, &free, app.framework.ndofs());

    app.solver = Newmark::new(&m, &k, 0.001);
    app.time = 0.0;
    app.paused = false;
}

fn world_to_screen(x: f64, y: f64, origin: (f32, f32), scale: f32) -> (f32, f32) {
    (origin.0 + x as f32 * scale, origin.1 - y as f32 * scale)
}

fn draw_framework(app: &App) {
    let origin = (screen_width() * 0.18, screen_height() * 0.62);
    let scale = 45.0_f32;
    let visual_scale = 12.0_f64;

    let u = match app.mode {
        Mode::Static => &app.static_u,
        Mode::Dynamic => &app.dynamic_u,
    };

    // Draw undeformed framework first.
    for beam in &app.framework.beams {
        let a = app.framework.nodes[beam.start];
        let b = app.framework.nodes[beam.end];
        let (x0, y0) = world_to_screen(a.x, a.y, origin, scale);
        let (x1, y1) = world_to_screen(b.x, b.y, origin, scale);
        draw_line(x0, y0, x1, y1, 1.5, DARKGRAY);
    }

    // Draw each deformed beam.
    // Adjacent beams share the same global node DOFs, so the framework
    // remains physically connected at every junction.
    for beam in &app.framework.beams {
        let ids = app.framework.element_global_dofs(beam);

        let element_u = [
            u[ids[0]], u[ids[1]], u[ids[2]], u[ids[3]], u[ids[4]], u[ids[5]],
        ];

        let start = app.framework.nodes[beam.start];

        let samples = 80;

        let mut previous: Option<(f32, f32)> = None;

        for i in 0..=samples {
            let s = i as f64 / samples as f64;

            // Undeformed point in world coordinates.
            let x = start.x + beam.length * beam.angle.cos() * s;

            let y = start.y + beam.length * beam.angle.sin() * s;

            // Deformed point is ALSO returned in world coordinates.
            let (dx, dy) = beam.deformed_point(x, y, &element_u, s, visual_scale);

            // Convert world coordinates to screen coordinates ONCE.
            let (screen_x, screen_y) = world_to_screen(dx as f64, dy as f64, origin, scale);

            if let Some((x0, y0)) = previous {
                draw_line(x0, y0, screen_x, screen_y, 5.0, SKYBLUE);
            }

            previous = Some((screen_x, screen_y));
        }
    }

    // Physical nodes.
    for (i, node) in app.framework.nodes.iter().enumerate() {
        let (px, py) = world_to_screen(node.x, node.y, origin, scale);
        let color = if i == 0 { RED } else { WHITE };
        draw_circle(px, py, if i == 0 { 6.0 } else { 4.0 }, color);
        draw_text(&format!("N{}", i), px + 7.0, py - 7.0, 16.0, LIGHTGRAY);
    }

    // Clamp at node 0.
    let n0 = app.framework.nodes[0];
    let (cx, cy) = world_to_screen(n0.x, n0.y, origin, scale);
    draw_line(cx, cy - 35.0, cx, cy + 35.0, 5.0, RED);
    for j in -4..=4 {
        let y = cy + j as f32 * 9.0;
        draw_line(cx - 15.0, y + 7.0, cx, y, 2.0, RED);
    }
}

fn draw_ui(app: &App) {
    draw_text(
        "Rust Bernoulli Beam FEM - Open Chain",
        25.0,
        32.0,
        26.0,
        WHITE,
    );
    draw_text(
        "1: static   2: dynamic   SPACE: pause   R: reset   +/-: amplitude",
        25.0,
        58.0,
        17.0,
        LIGHTGRAY,
    );

    let mode_name = match app.mode {
        Mode::Static => "STATIC EQUILIBRIUM",
        Mode::Dynamic => "DYNAMIC / FIRST GLOBAL MODE",
    };
    draw_text(mode_name, 25.0, 92.0, 21.0, YELLOW);

    draw_text(
        &format!(
            "Nodes: {}   Beams: {}",
            app.framework.nodes.len(),
            app.framework.beams.len()
        ),
        25.0,
        120.0,
        17.0,
        WHITE,
    );
    draw_text(
        &format!("Global DOFs: {}", app.framework.ndofs()),
        25.0,
        144.0,
        17.0,
        WHITE,
    );
    draw_text(
        &format!("First natural frequency = {:.3} Hz", app.frequency),
        25.0,
        168.0,
        17.0,
        GREEN,
    );

    if app.mode == Mode::Dynamic {
        draw_text(&format!("t = {:.3} s", app.time), 25.0, 196.0, 17.0, WHITE);
        draw_text(
            if app.paused { "PAUSED" } else { "RUNNING" },
            25.0,
            220.0,
            17.0,
            if app.paused { ORANGE } else { GREEN },
        );
    }

    draw_text(
        "Beam geometry is defined by lengths and angles in main.rs.",
        25.0,
        screen_height() - 28.0,
        15.0,
        GRAY,
    );
}

#[macroquad::main("Bernoulli Beam Framework FEM")]
async fn main() {
    let properties = BeamProperties::default();

    // Open, end-to-end chain. Angles are measured counter-clockwise from +x.
    // Change these arrays to experiment with the framework geometry.
    let lengths = [4.0, 3.0, 3.5, 2.5];
    let angles = [0.0, 0.55, -0.25, 0.65];

    let framework = Framework::chain(&lengths, &angles, properties);
    let mut app = build_app(framework);

    loop {
        clear_background(Color::from_rgba(16, 20, 28, 255));

        if is_key_pressed(KeyCode::Key1) {
            app.mode = Mode::Static;
        }
        if is_key_pressed(KeyCode::Key2) {
            app.mode = Mode::Dynamic;
        }
        if is_key_pressed(KeyCode::Space) && app.mode == Mode::Dynamic {
            app.paused = !app.paused;
        }
        if is_key_pressed(KeyCode::R) {
            reset_dynamic(&mut app);
        }
        if is_key_pressed(KeyCode::Minus) {
            app.amplitude = (app.amplitude * 0.8).max(0.02);
            reset_dynamic(&mut app);
        }
        if is_key_pressed(KeyCode::Equal) {
            app.amplitude = (app.amplitude * 1.25).min(2.0);
            reset_dynamic(&mut app);
        }

        if app.mode == Mode::Dynamic && !app.paused {
            let dt_phys = 0.001;
            let substeps = 2;

            let (k, m, _f, free) = app.framework.reduce_clamped();
            let ur = DVector::from_iterator(free.len(), free.iter().map(|&idx| app.dynamic_u[idx]));
            let vr = DVector::from_iterator(free.len(), free.iter().map(|&idx| app.dynamic_v[idx]));
            let ar = DVector::from_iterator(free.len(), free.iter().map(|&idx| app.dynamic_a[idx]));

            let mut ur2 = ur;
            let mut vr2 = vr;
            let mut ar2 = ar;

            let solver = Newmark::new(&m, &k, dt_phys);
            let zero = DVector::zeros(k.nrows());

            for _ in 0..substeps {
                let (u2, v2, a2) = solver.step(&m, &k, &ur2, &vr2, &ar2, &zero);
                ur2 = u2;
                vr2 = v2;
                ar2 = a2;
                app.time += dt_phys;
            }

            app.dynamic_u = Framework::expand_free(&ur2, &free, app.framework.ndofs());
            app.dynamic_v = Framework::expand_free(&vr2, &free, app.framework.ndofs());
            app.dynamic_a = Framework::expand_free(&ar2, &free, app.framework.ndofs());
        }

        draw_framework(&app);
        draw_ui(&app);
        next_frame().await;
    }
}
