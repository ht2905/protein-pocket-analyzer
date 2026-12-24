# Editorial PyMOL demo scenes for all 5 real structures in data/raw/.
# Palette matches the presentation deck: alabaster #FAF8F5, teal #1B4D47, vermilion #B43B28.
# Run from repo root via: ./scripts/open_pymol_demo.sh [all|build|1hsg|4hhb|1c1g|1aon|4v5d]

reinitialize
bg_color 0xFAF8F5
set depth_cue, 0
set ray_shadows, 0
set orthoscopic, 1
set valence, 0
set antialias, 2
set cartoon_fancy_helices, 0
set cartoon_sampling, 4
set sphere_quality, 1
set stick_radius, 0.16

# ---------------------------------------------------------------------------
# 1. 1HSG (HIV-1 protease, 1,559 non-water atoms) + MK1 ligand + 4 A pocket
# ---------------------------------------------------------------------------
load data/raw/1HSG.pdb, 1hsg
remove 1hsg and resn HOH
hide everything, 1hsg
show surface, 1hsg and polymer
color 0xD8D5CE, 1hsg and polymer
set transparency, 0.55, 1hsg and polymer

select 1hsg_mk1, 1hsg and resn MK1
show sticks, 1hsg_mk1
show spheres, 1hsg_mk1
set sphere_scale, 0.22, 1hsg_mk1
color 0xB43B28, 1hsg_mk1

select 1hsg_pocket_4A, byres (1hsg and polymer within 4.0 of 1hsg_mk1)
show sticks, 1hsg_pocket_4A
color 0x1B4D47, 1hsg_pocket_4A

disable all
enable 1hsg
orient 1hsg
zoom 1hsg, 4
scene 1hsg_overview, store, 1HSG overview (1,559 atoms)

orient 1hsg_mk1
zoom 1hsg_mk1, 6
scene 1hsg_pocket, store, 1HSG MK1 + 4 A pocket shell

# ---------------------------------------------------------------------------
# 2. 4HHB (Hemoglobin tetramer, 4,558 non-water atoms, chains A-D + HEM)
# ---------------------------------------------------------------------------
load data/raw/4HHB.pdb, 4hhb
remove 4hhb and resn HOH
hide everything, 4hhb
show cartoon, 4hhb and polymer
color 0x1B4D47, 4hhb and chain A
color 0x2F6B9A, 4hhb and chain B
color 0x526068, 4hhb and chain C
color 0x8BA3B0, 4hhb and chain D

select 4hhb_hem, 4hhb and resn HEM
show sticks, 4hhb_hem
color 0xB43B28, 4hhb_hem

disable all
enable 4hhb
orient 4hhb
zoom 4hhb, 4
scene 4hhb_tetramer, store, 4HHB tetramer (4,558 atoms, HEM in red)

# ---------------------------------------------------------------------------
# 3. 1C1G (Tropomyosin coiled-coil, 9,160 atoms, chains A-D)
# ---------------------------------------------------------------------------
load data/raw/1C1G.pdb, 1c1g
hide everything, 1c1g
show cartoon, 1c1g and polymer
color 0x1B4D47, 1c1g and chain A
color 0x2F6B9A, 1c1g and chain B
color 0x526068, 1c1g and chain C
color 0x8BA3B0, 1c1g and chain D

disable all
enable 1c1g
orient 1c1g
zoom 1c1g, 4
scene 1c1g_coiled_coil, store, 1C1G elongated coiled-coil (9,160 atoms)

# ---------------------------------------------------------------------------
# 4. 1AON (GroEL-GroES cage, 58,870 atoms) - cartoon only for smooth FPS
# ---------------------------------------------------------------------------
load data/raw/1AON.pdb, 1aon
remove 1aon and resn HOH
hide everything, 1aon
set cartoon_sampling, 2, 1aon
show cartoon, 1aon and polymer
color 0x4A6B67, 1aon and polymer

disable all
enable 1aon
orient 1aon
zoom 1aon, 6
scene 1aon_cage, store, 1AON GroEL-GroES cage (58,870 atoms)

# ---------------------------------------------------------------------------
# 5. 4V5D (70S ribosome, 296,042 atoms) - CA/P spheres for fast rotation
# ---------------------------------------------------------------------------
load data/raw/4V5D.cif.gz, 4v5d
remove 4v5d and resn HOH
hide everything, 4v5d
show spheres, 4v5d and name CA+P
set sphere_scale, 0.85, 4v5d and name CA+P
color 0x526068, 4v5d and name CA
color 0x1B4D47, 4v5d and name P

disable all
enable 4v5d
orient 4v5d
zoom 4v5d, 8
scene 4v5d_ribosome, store, 4V5D 70S ribosome (296,042 atoms, CA/P trace)

# Default landing scene
deselect
scene 1hsg_pocket, recall
