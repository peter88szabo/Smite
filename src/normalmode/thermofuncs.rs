use crate::normalmode::inertia::get_brot;

const PI: f64 = std::f64::consts::PI;
const PI_SQ: f64 = PI * PI;
const TWOPI: f64 = 2.0 * PI;

const CLIGHT: f64 = 137.035999074;
const AMU_TO_ELECMASS: f64 = 1822.88848628;

const HPLANCK_AU: f64 = TWOPI;
const HPLANCK_AU_SQ: f64 = TWOPI * TWOPI;

const AU_TO_KJ: f64 = 2625.5;
const AU_TO_KCAL: f64 = 627.51;

const RGAS_AU: f64 = 8.31446261815324 / 1000.0 / AU_TO_KJ; // Hartree/mol/K
const CM1_TO_K: f64 = 1.43877;
const CM1_TO_HARTREE: f64 = 4.55635e-6;
const CM1_TO_KCAL: f64 = 2.85914e-3;
const PASCAL_TO_AU: f64 = 1.0e-13 / 2.9421912;

// SI constants needed ONLY for Grimme free-rotor entropy (dimensionless inside ln)
const PLANCK_SI: f64 = 6.62607015e-34; // J*s
const BOLTZMANN_SI: f64 = 1.380649e-23; // J/K
const RGAS_SI: f64 = 8.31446261815324; // J/mol/K
const CLIGHT_SI: f64 = 2.99792458e8; // m/s

// 1 Hartree/mol = AU_TO_KJ kJ/mol = AU_TO_KJ*1000 J/mol
const J_PER_HARTREE_PER_MOL: f64 = AU_TO_KJ * 1000.0;

// Grimme default average moment of inertia (kg*m^2)
const GRIMME_BAV_SI: f64 = 1.0e-44;

// Damping exponent in Grimme qRRHO
const GRIMME_ALPHA: f64 = 4.0;

#[derive(Debug, Clone)]
pub struct ThermoResults {
    pub pfelec: f64,
    pub pftrans: f64,
    pub pfrot: f64,
    pub pfvib: f64,
    pub pftot: f64,

    pub uelec: f64,
    pub utrans: f64,
    pub urot: f64,
    pub uvib: f64,
    pub utherm: f64,
    pub utot: f64,

    pub helec: f64,
    pub htrans: f64,
    pub hrot: f64,
    pub hvib: f64,
    pub htherm: f64,
    pub htot: f64,

    pub felec: f64,
    pub ftrans: f64,
    pub frot: f64,
    pub fvib: f64,
    pub ftherm: f64,
    pub ftot: f64,

    pub gelec: f64,
    pub gtrans: f64,
    pub grot: f64,
    pub gvib: f64,
    pub gtherm: f64,
    pub gtot: f64,

    pub selec: f64,
    pub strans: f64,
    pub srot: f64,
    pub svib: f64,
    pub stherm: f64,
    pub stot: f64,

    pub cvelec: f64,
    pub cvtrans: f64,
    pub cvrot: f64,
    pub cvvib: f64,
    pub cvtherm: f64,
    pub cvtot: f64,

    pub cpelec: f64,
    pub cptrans: f64,
    pub cprot: f64,
    pub cpvib: f64,
    pub cptherm: f64,
    pub cptot: f64,

    pub zpe: f64,
}

pub fn freqs_au_to_cm1(freqs_au: &[f64]) -> Vec<f64> {
    let c1 = 1.0 / 0.529_177_2; // Angstrom -> bohr
    let c9 = 1.0e8 * c1; // frequency in cm^-1 -> bohr^-1
    freqs_au
        .iter()
        .map(|&omega| omega / CLIGHT * c9 / (std::f64::consts::PI * 2.0))
        .collect()
}

/// Electronic contributions per mole (Hartree, Hartree/K), from levels (energy above the ground level in cm-1,
/// degeneracy), with x_j = eps_j / (k_B T):
///   q = sum_j g_j e^(-x_j),  U = H = RT <x>,  F = G = -RT ln q,  S = (U - F)/T,  Cv = Cp = R (<x^2> - <x>^2),
/// where <f> = sum_j g_j f(x_j) e^(-x_j) / q (canonical averages over the levels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectronicContributions {
    pub partition_function: f64,
    pub internal_energy: f64,
    pub free_energy: f64,
    pub entropy: f64,
    pub heat_capacity: f64,
}

pub fn electronic_contributions(levels: &[(f64, f64)], temp: f64) -> ElectronicContributions {
    let rt = RGAS_AU * temp;
    let (mut q, mut sum_x, mut sum_x2) = (0.0, 0.0, 0.0);
    for &(eps, g) in levels {
        let x = CM1_TO_K * eps / temp;
        let w = g * (-x).exp();
        q += w;
        sum_x += w * x;
        sum_x2 += w * x * x;
    }
    let (mean, mean_sq) = (sum_x / q, sum_x2 / q);
    let internal_energy = rt * mean;
    let free_energy = -rt * q.ln();
    ElectronicContributions {
        partition_function: q,
        internal_energy,
        free_energy,
        entropy: (internal_energy - free_energy) / temp,
        heat_capacity: RGAS_AU * (mean_sq - mean * mean),
    }
}

/// `eval_thermo_with_electronic_levels` with the ground level alone, of degeneracy `multiplicity` (1 if not positive).
pub fn eval_thermo(
    freqs_cm1: &[f64],
    brot_cm1: &[f64],
    mass_amu_total: f64,
    multiplicity: f64,
    temp: f64,
    pressure: f64,
    freq_cutoff: f64,
    symmetry_number: f64,
    chirality_number: f64,
) -> ThermoResults {
    let ground = [(0.0, if multiplicity > 0.0 { multiplicity } else { 1.0 })];
    eval_thermo_with_electronic_levels(
        freqs_cm1,
        brot_cm1,
        mass_amu_total,
        &ground,
        temp,
        pressure,
        freq_cutoff,
        symmetry_number,
        chirality_number,
    )
}

/// Thermochemistry with electronic levels (energy above the ground level in cm-1, degeneracy; `electronic_contributions`).
pub fn eval_thermo_with_electronic_levels(
    freqs_cm1: &[f64],
    brot_cm1: &[f64],
    mass_amu_total: f64,
    electronic_levels: &[(f64, f64)],
    temp: f64,
    pressure: f64,
    freq_cutoff: f64,
    symmetry_number: f64,
    chirality_number: f64,
) -> ThermoResults {
    let mut thermo = ThermoResults {
        pfelec: 1.0,
        pftrans: 1.0,
        pfrot: 1.0,
        pfvib: 1.0,
        pftot: 1.0,
        uelec: 0.0,
        utrans: 0.0,
        urot: 0.0,
        uvib: 0.0,
        utherm: 0.0,
        utot: 0.0,
        helec: 0.0,
        htrans: 0.0,
        hrot: 0.0,
        hvib: 0.0,
        htherm: 0.0,
        htot: 0.0,
        felec: 0.0,
        ftrans: 0.0,
        frot: 0.0,
        fvib: 0.0,
        ftherm: 0.0,
        ftot: 0.0,
        gelec: 0.0,
        gtrans: 0.0,
        grot: 0.0,
        gvib: 0.0,
        gtherm: 0.0,
        gtot: 0.0,
        selec: 0.0,
        strans: 0.0,
        srot: 0.0,
        svib: 0.0,
        stherm: 0.0,
        stot: 0.0,
        cvelec: 0.0,
        cvtrans: 0.0,
        cvrot: 0.0,
        cvvib: 0.0,
        cvtherm: 0.0,
        cvtot: 0.0,
        cpelec: 0.0,
        cptrans: 0.0,
        cprot: 0.0,
        cpvib: 0.0,
        cptherm: 0.0,
        cptot: 0.0,
        zpe: 0.0,
    };

    all_electronic(&mut thermo, electronic_levels, temp);
    all_translation(&mut thermo, mass_amu_total, pressure, temp);
    all_rotations(
        &mut thermo,
        brot_cm1,
        temp,
        symmetry_number,
        chirality_number,
    );
    all_vibrations(&mut thermo, freqs_cm1, temp, freq_cutoff);

    thermo.utherm = thermo.uelec + thermo.utrans + thermo.urot + thermo.uvib;
    thermo.htherm = thermo.helec + thermo.htrans + thermo.hrot + thermo.hvib;
    thermo.stherm = thermo.selec + thermo.strans + thermo.srot + thermo.svib;
    thermo.ftherm = thermo.felec + thermo.ftrans + thermo.frot + thermo.fvib;
    thermo.gtherm = thermo.gelec + thermo.gtrans + thermo.grot + thermo.gvib;
    thermo.cvtherm = thermo.cvelec + thermo.cvtrans + thermo.cvrot + thermo.cvvib;
    thermo.cptherm = thermo.cpelec + thermo.cptrans + thermo.cprot + thermo.cpvib;

    thermo.utot = thermo.utherm + thermo.zpe;
    thermo.htot = thermo.htherm + thermo.zpe;
    thermo.ftot = thermo.ftherm + thermo.zpe;
    thermo.gtot = thermo.gtherm + thermo.zpe;

    thermo.stot = thermo.stherm;
    thermo.cvtot = thermo.cvtherm;
    thermo.cptot = thermo.cptherm;

    thermo.pftot = thermo.pfelec * thermo.pftrans * thermo.pfrot * thermo.pfvib;
    thermo
}

pub fn print_thermo(thermo: &ThermoResults, temp: f64, freq_cutoff: f64, elec_energy: Option<f64>) {
    let print_uhfg = |label: &str, u: f64, h: f64, f: f64, g: f64| {
        println!(
            "{:<14} {:>12.6}  {:>12.6}  {:>12.6}  {:>12.6}",
            label, u, h, f, g
        );
    };
    let print_scc = |label: &str, s: f64, cv: f64, cp: f64| {
        println!("{:<14} {:>12.6}  {:>12.6}  {:>12.6}", label, s, cv, cp);
    };

    println!();
    println!("========================= Thermochemistry =========================");
    println!("T = {:.2} K", temp);
    println!(
        "ZPE: {:>12.6} Eh  ({:>10.3} kcal/mol)",
        thermo.zpe,
        thermo.zpe * CM1_TO_KCAL / CM1_TO_HARTREE
    );
    println!("qRRHO cutoff: {:.1} cm-1", freq_cutoff);

    println!();
    println!("---- Energy Contributions (Eh) ----");
    println!(
        "{:<14} {:>12}  {:>12}  {:>12}  {:>12}",
        "", "U", "H", "F", "G"
    );
    print_uhfg(
        "Electronic",
        thermo.uelec,
        thermo.helec,
        thermo.felec,
        thermo.gelec,
    );
    print_uhfg(
        "Trans",
        thermo.utrans,
        thermo.htrans,
        thermo.ftrans,
        thermo.gtrans,
    );
    print_uhfg("Rot", thermo.urot, thermo.hrot, thermo.frot, thermo.grot);
    print_uhfg("Vib", thermo.uvib, thermo.hvib, thermo.fvib, thermo.gvib);
    print_uhfg(
        "Thermal",
        thermo.utherm,
        thermo.htherm,
        thermo.ftherm,
        thermo.gtherm,
    );
    println!("{:-<66}", "");
    print_uhfg(
        "Total(Eh)",
        thermo.utot,
        thermo.htot,
        thermo.ftot,
        thermo.gtot,
    );
    print_uhfg(
        "Total(kcal/mol)",
        thermo.utot * AU_TO_KCAL,
        thermo.htot * AU_TO_KCAL,
        thermo.ftot * AU_TO_KCAL,
        thermo.gtot * AU_TO_KCAL,
    );

    println!();
    if let Some(e_elec) = elec_energy {
        println!("Electronic energy (Eh): {:>12.6}", e_elec);
        println!("Electronic + ZPE (Eh): {:>12.6}", e_elec + thermo.zpe);
        println!(
            "{:<14} {:>12}  {:>12}  {:>12}  {:>12}",
            "Total+E_elec", "U", "H", "F", "G"
        );
        print_uhfg(
            "Eh",
            e_elec + thermo.utot,
            e_elec + thermo.htot,
            e_elec + thermo.ftot,
            e_elec + thermo.gtot,
        );
    } else {
        println!("Electronic energy (Eh): n/a");
    }

    println!();
    println!("---- Entropy & Heat Capacities (Eh/K) ----");
    println!("{:<14} {:>12}  {:>12}  {:>12}", "", "S", "Cv", "Cp");
    print_scc("Electronic", thermo.selec, thermo.cvelec, thermo.cpelec);
    print_scc("Trans", thermo.strans, thermo.cvtrans, thermo.cptrans);
    print_scc("Rot", thermo.srot, thermo.cvrot, thermo.cprot);
    print_scc("Vib", thermo.svib, thermo.cvvib, thermo.cpvib);
    print_scc("Thermal", thermo.stherm, thermo.cvtherm, thermo.cptherm);
    println!("{:-<49}", "");
    print_scc("Total", thermo.stot, thermo.cvtot, thermo.cptot);
    println!(
        "S_total*T = {:>10.3} kcal/mol",
        thermo.stot * temp * AU_TO_KCAL
    );
}

pub fn brot_from_coords(xyz_bohr: &[[f64; 3]], mass_amu: &[f64]) -> Vec<f64> {
    let bohr_to_ang = 0.529_177_210_9;
    let mut xyz_ang = Vec::with_capacity(xyz_bohr.len());
    for c in xyz_bohr {
        xyz_ang.push([c[0] * bohr_to_ang, c[1] * bohr_to_ang, c[2] * bohr_to_ang]);
    }
    let brot = get_brot(&xyz_ang, &mass_amu.to_vec());
    vec![brot[0], brot[1], brot[2]]
}

fn all_electronic(thermo: &mut ThermoResults, electronic_levels: &[(f64, f64)], temp: f64) {
    let e = electronic_contributions(electronic_levels, temp);
    thermo.pfelec = e.partition_function;
    thermo.felec = e.free_energy;
    thermo.uelec = e.internal_energy;
    thermo.helec = e.internal_energy;
    thermo.selec = e.entropy;
    thermo.gelec = e.free_energy;
    thermo.cvelec = e.heat_capacity;
    thermo.cpelec = e.heat_capacity;
}

fn all_translation(thermo: &mut ThermoResults, mass_amu_total: f64, pressure: f64, temp: f64) {
    let RT = RGAS_AU * temp;
    let mass = mass_amu_total * AMU_TO_ELECMASS;

    let mut lam = f64::sqrt(TWOPI * mass * RT / HPLANCK_AU_SQ);
    lam = lam * lam * lam;

    let vol = RT / (pressure * PASCAL_TO_AU);
    let q0 = lam * vol;
    let pf = std::f64::consts::E * q0;

    let F = -RT * pf.ln();
    let U = 1.5 * RT;
    let H = 2.5 * RT;
    let S = (U - F) / temp;
    let G = H - temp * S;

    thermo.pftrans = pf;
    thermo.ftrans = F;
    thermo.utrans = U;
    thermo.htrans = H;
    thermo.strans = S;
    thermo.gtrans = G;

    thermo.cvtrans = 1.5 * RGAS_AU;
    thermo.cptrans = 2.5 * RGAS_AU;
}

fn all_rotations(
    thermo: &mut ThermoResults,
    brot: &[f64],
    temp: f64,
    symmetry_number: f64,
    chirality_number: f64,
) {
    let RT = RGAS_AU * temp;

    if brot.is_empty() {
        thermo.pfrot = 1.0;
        thermo.frot = 0.0;
        thermo.urot = 0.0;
        thermo.hrot = 0.0;
        thermo.srot = 0.0;
        thermo.grot = 0.0;
        thermo.cvrot = 0.0;
        thermo.cprot = 0.0;
        return;
    }

    assert!(symmetry_number.is_finite() && symmetry_number > 0.0);
    assert!(chirality_number.is_finite() && chirality_number > 0.0);
    let sigma = symmetry_number;
    let chiral = chirality_number;

    let eps = 1.0e-12;
    let has_zero = brot.iter().any(|b| *b <= eps);
    let nonzero: Vec<f64> = brot.iter().copied().filter(|b| *b > eps).collect();

    // Three zero rotational constants identify an atom/non-rotating object.
    if nonzero.is_empty() {
        return;
    }

    let (pf, dof) = if has_zero || nonzero.len() <= 1 {
        let brot_cm1 = if !nonzero.is_empty() {
            nonzero.iter().sum::<f64>() / (nonzero.len() as f64)
        } else {
            brot[0].max(1.0e-6)
        };
        let theta_r = brot_cm1 * CM1_TO_K;
        let q = (temp / theta_r) * (chiral / sigma);
        (q, 2.0)
    } else {
        let a = nonzero[0] * CM1_TO_K;
        let b = nonzero[1] * CM1_TO_K;
        let c = nonzero[2] * CM1_TO_K;
        let denom = f64::sqrt(a * b * c);
        let q = f64::sqrt(PI) * temp.powf(1.5) / denom * (chiral / sigma);
        (q, 3.0)
    };

    let F = -RT * pf.ln();
    let U = 0.5 * dof * RT;
    let H = U;
    let S = (U - F) / temp;
    let G = F;

    thermo.pfrot = pf;
    thermo.frot = F;
    thermo.urot = U;
    thermo.hrot = H;
    thermo.srot = S;
    thermo.grot = G;

    thermo.cvrot = 0.5 * dof * RGAS_AU;
    thermo.cprot = thermo.cvrot;
}

fn all_vibrations(thermo: &mut ThermoResults, freqs_cm1: &[f64], temp: f64, freq_cutoff: f64) {
    let RT = RGAS_AU * temp;

    let mut Uvib = 0.0;
    let mut Hvib = 0.0;
    let mut Fvib = 0.0;
    let mut Svib = 0.0;
    let mut Cvib = 0.0;
    let mut PFvib = 1.0;
    let mut zpe = 0.0;

    for &omega_cm1 in freqs_cm1 {
        if omega_cm1 <= 0.0 {
            continue;
        }

        zpe += 0.5 * omega_cm1 * CM1_TO_HARTREE;

        let x = (CM1_TO_K * omega_cm1) / temp;
        let ex = f64::exp(x);
        let U_mode = omega_cm1 * CM1_TO_HARTREE / (ex - 1.0);
        let H_mode = U_mode;

        let Cv_mode = RGAS_AU * x * x * ex / ((ex - 1.0) * (ex - 1.0));

        // Grimme qRRHO mixing (Chem. Eur. J. 18, 9955 (2012)) for EVERY mode; the damping
        // w -> 1 makes high modes pure RRHO smoothly, and freq_cutoff = 0 gives RRHO.
        let S_mode = grimme_entropy_qrrho(omega_cm1, freq_cutoff, temp);

        let F_mode = U_mode - temp * S_mode;
        let PF_mode = f64::exp(-F_mode / RT);

        Uvib += U_mode;
        Hvib += H_mode;
        Svib += S_mode;
        Fvib += F_mode;
        Cvib += Cv_mode;
        PFvib *= PF_mode;
    }

    thermo.uvib = Uvib;
    thermo.hvib = Hvib;
    thermo.svib = Svib;
    thermo.fvib = Fvib;
    thermo.gvib = Fvib;

    thermo.cvvib = Cvib;
    thermo.cpvib = Cvib;
    thermo.pfvib = PFvib;
    thermo.zpe = zpe;
}

fn entropy_vib_rrho(omega_cm1: f64, temp: f64) -> f64 {
    if omega_cm1 <= 0.0 {
        return 0.0;
    }
    let x = (CM1_TO_K * omega_cm1) / temp;
    if x < 1.0e-12 {
        return 0.0;
    }
    let ex = f64::exp(x);
    let term = x / (ex - 1.0) - f64::ln(1.0 - f64::exp(-x));
    RGAS_AU * term
}

fn entropy_free_rotor(omega_cm1: f64, temp: f64, bav_si: f64) -> f64 {
    if omega_cm1 <= 0.0 {
        return 0.0;
    }

    let omega_m1 = omega_cm1 * 100.0;
    let nu_s1 = CLIGHT_SI * omega_m1;
    let mu = PLANCK_SI / (8.0 * PI_SQ * nu_s1);
    let mu_prime = mu * bav_si / (mu + bav_si);

    let factor = 8.0 * PI.powi(3) * mu_prime * BOLTZMANN_SI * temp / (PLANCK_SI * PLANCK_SI);

    let s_si = RGAS_SI * (0.5 + 0.5 * factor.ln());
    s_si / J_PER_HARTREE_PER_MOL
}

fn grimme_damp(omega_cm1: f64, freq_cutoff_cm1: f64) -> f64 {
    let ratio = freq_cutoff_cm1 / omega_cm1;
    1.0 / (1.0 + ratio.powf(GRIMME_ALPHA))
}

fn grimme_entropy_qrrho(omega_cm1: f64, freq_cutoff_cm1: f64, temp: f64) -> f64 {
    if omega_cm1 <= 0.0 {
        return 0.0;
    }
    let w = grimme_damp(omega_cm1, freq_cutoff_cm1);
    let s_rrho = entropy_vib_rrho(omega_cm1, temp);
    let s_fr = entropy_free_rotor(omega_cm1, temp, GRIMME_BAV_SI);
    w * s_rrho + (1.0 - w) * s_fr
}
