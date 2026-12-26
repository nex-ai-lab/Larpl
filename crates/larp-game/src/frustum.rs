//! Unprojects the culling view's viewport corners at depths 0 and 1.

pub type Matrix = [[f32; 4]; 4];
pub type Point = [f32; 4];

pub const CORNER: usize = 0x55ca220;
pub const CALLERS: [usize; 8] = [
    0xa1c6c9, 0xa1c6e6, 0xa1c703, 0xa1c720, 0xa1c8ab, 0xa1c8cd, 0xa1c8ef, 0xa1c914,
];
pub const VIEW: usize = 0x40;
pub const PROJECTION: usize = 0x80;
pub const VIEWPORT: usize = 0x200;

const ENTRY: &[u8] = &[
    0x48, 0x81, 0xec, 0x88, 0, 0, 0, 0xc5, 0x78, 0x29, 0x6c, 0x24, 0x70,
];
const DEPTH_ZERO_STORE: &[u8] = &[0xc4, 0xc1, 0x78, 0x29, 0x09];
const DEPTH_ONE_STORE: &[u8] = &[0xc5, 0xf8, 0x29, 0x00];

pub fn call_bytes(rva: usize) -> [u8; 5] {
    let [a, b, c, d] = ((CORNER as i32) - (rva as i32 + 5)).to_le_bytes();
    [0xe8, a, b, c, d]
}

pub fn signature_mismatch(mut matches: impl FnMut(usize, &[u8]) -> bool) -> Option<usize> {
    [
        (CORNER, ENTRY),
        (0x55ca5c0, DEPTH_ZERO_STORE),
        (0x55ca5d8, DEPTH_ONE_STORE),
    ]
    .into_iter()
    .find_map(|(rva, bytes)| (!matches(rva, bytes)).then_some(rva))
    .or_else(|| {
        CALLERS
            .into_iter()
            .find(|&rva| !matches(rva, &call_bytes(rva)))
    })
}

type Wide = [[f64; 4]; 4];

fn widen(matrix: Matrix) -> Wide {
    matrix.map(|row| row.map(f64::from))
}

fn mul(left: Wide, right: Wide) -> Wide {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let [a, b, c, d] = left[i];
            a * right[0][j] + b * right[1][j] + c * right[2][j] + d * right[3][j]
        })
    })
}

/// The title uses row vectors with view, projection and then viewport. Solve
/// the two inverse transformations together and divide by w before narrowing.
pub fn corners(
    view: Matrix,
    projection: Matrix,
    viewport: Matrix,
    x: f32,
    y: f32,
) -> Option<(Point, Point)> {
    let world_to_pixel = mul(mul(widen(view), widen(projection)), widen(viewport));
    let pixel = [f64::from(x), f64::from(y)];
    let depth_zero = [pixel[0], pixel[1], 0.0, 1.0];
    let depth_one = [pixel[0], pixel[1], 1.0, 1.0];
    let mut rows = [[0.0; 6]; 4];
    for (i, row) in rows.iter_mut().enumerate() {
        let coefficients = world_to_pixel.map(|source| source[i]);
        let scale = coefficients
            .iter()
            .fold(0.0f64, |scale, value| scale.max(value.abs()));
        if scale == 0.0 || !coefficients.iter().all(|value| value.is_finite()) {
            return None;
        }
        let reciprocal = scale.recip();
        row[..4].copy_from_slice(&coefficients.map(|value| value * reciprocal));
        row[4] = depth_zero[i] * reciprocal;
        row[5] = depth_one[i] * reciprocal;
    }

    // Gauss-Jordan elimination with scaled partial pivoting. Both depths share
    // the same factorization, including the pivot choices.
    for column in 0..4 {
        let mut pivot = column;
        for candidate in column + 1..4 {
            if rows[candidate][column].abs() > rows[pivot][column].abs() {
                pivot = candidate;
            }
        }
        let divisor = rows[pivot][column];
        if divisor.abs() <= 16.0 * f64::EPSILON {
            return None;
        }
        rows.swap(column, pivot);
        let reciprocal = divisor.recip();
        for value in &mut rows[column][column..] {
            *value *= reciprocal;
        }
        let solved = rows[column];
        for (_, row) in rows.iter_mut().enumerate().filter(|(i, _)| *i != column) {
            let factor = row[column];
            row[column] = 0.0;
            for j in column + 1..6 {
                row[j] -= factor * solved[j];
            }
        }
    }

    let point = |column: usize| {
        let [x, y, z, w] = rows.map(|row| row[column]);
        let spatial = x.abs().max(y.abs()).max(z.abs());
        if !w.is_finite() || w.abs() <= f64::EPSILON * spatial {
            return None;
        }
        let point = [(x / w) as f32, (y / w) as f32, (z / w) as f32, 1.0];
        point.iter().all(|value| value.is_finite()).then_some(point)
    };
    Some((point(4)?, point(5)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: Matrix = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn perspective(handedness: f32, ratio: f32, near: f32) -> Matrix {
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, ratio * handedness, handedness],
            [0.0, 0.0, -near * ratio, 0.0],
        ]
    }

    #[test]
    fn both_handednesses_keep_depth_order_and_viewport_y_flip() {
        let mut view = IDENTITY;
        view[3][0] = -10.0;
        view[3][1] = -20.0;
        let viewport = [
            [400.0, 0.0, 0.0, 0.0],
            [0.0, -300.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [400.0, 300.0, 0.0, 1.0],
        ];

        for direction in [-1.0, 1.0] {
            let projection = perspective(direction, 1.25, 2.0);
            let (near, far) = corners(view, projection, viewport, 800.0, 0.0).unwrap();
            assert_eq!(near, [11.0, 20.5, direction * 2.0, 1.0]);
            assert_eq!(far, [15.0, 22.5, direction * 10.0, 1.0]);
        }
    }

    #[test]
    fn reverse_depth_keeps_the_two_abi_outputs_in_pixel_depth_order() {
        let mut projection = perspective(1.0, 1.25, 2.0);
        projection[2][2] = -0.25;
        projection[3][2] = 2.5;
        let (zero, one) = corners(IDENTITY, projection, IDENTITY, 0.0, 0.0).unwrap();
        assert_eq!(zero, [0.0, 0.0, 10.0, 1.0]);
        assert_eq!(one, [0.0, 0.0, 2.0, 1.0]);
    }

    #[test]
    fn sub_ulp_camera_motion_does_not_move_the_rounded_far_corner() {
        let ratio = f32::from_bits(1.0f32.to_bits() + 8);
        let projection = perspective(1.0, ratio, 0.25);
        let mut view = IDENTITY;
        let first = -5375.75f32;
        let next = f32::from_bits(first.to_bits() + 1);

        // This centered view reduces to a 2x2 depth/w solve. Compose its
        // translated depth row in single precision for the comparison.
        let far_f32 = |translation: f32| {
            let depth_offset = translation.mul_add(ratio, projection[3][2]);
            (translation - depth_offset) / (ratio - 1.0)
        };
        assert_eq!((far_f32(first) - far_f32(next)).abs(), 512.0);

        let far = [first, next].map(|translation| {
            view[3][2] = translation;
            corners(view, projection, IDENTITY, 0.0, 0.0).unwrap().1[2]
        });
        assert_eq!(far, [267_520.0, 267_520.0]);
        assert!((first - next).abs() < far[0].next_up() - far[0]);
    }

    #[test]
    fn unusable_inverses_leave_both_outputs_to_the_original_call() {
        let singular = [[0.0; 4]; 4];
        let infinite_far = perspective(1.0, 1.0, 0.25);
        assert!(corners(singular, IDENTITY, IDENTITY, 0.0, 0.0).is_none());
        assert!(corners(IDENTITY, infinite_far, IDENTITY, 0.0, 0.0).is_none());
        assert!(corners(IDENTITY, IDENTITY, IDENTITY, f32::NAN, 0.0).is_none());
    }

    #[test]
    fn all_eight_expected_calls_target_the_same_corner_function() {
        let expected = [
            [0xe8, 0x52, 0xdb, 0xba, 0x04],
            [0xe8, 0x35, 0xdb, 0xba, 0x04],
            [0xe8, 0x18, 0xdb, 0xba, 0x04],
            [0xe8, 0xfb, 0xda, 0xba, 0x04],
            [0xe8, 0x70, 0xd9, 0xba, 0x04],
            [0xe8, 0x4e, 0xd9, 0xba, 0x04],
            [0xe8, 0x2c, 0xd9, 0xba, 0x04],
            [0xe8, 0x07, 0xd9, 0xba, 0x04],
        ];
        assert_eq!(CALLERS.map(call_bytes), expected);
        for rva in CALLERS {
            assert_eq!(
                signature_mismatch(|candidate, _| candidate != rva),
                Some(rva)
            );
        }
    }
}
