NTf2- (bis(trifluoromethylsulfonyl)imide) fixtures for the mktop-forcefield check.

- ntf2-anion.pdb: HF/6-31+G(d,p) geometry (GaussView export), elements in columns 77-78.
- ntf2_mktop_opls.top: MKTOP 2.0 output, `mktop.pl -ff opls -conect no` on that PDB with
  CL&P charges (space-separated); the #include path generalised.
- ani_lintf2.itp: the hand-finished topology of the 2023-24 LiTFSI-water project (CL&P charges,
  bonds, angles and RB dihedrals; the malformed N improper commented out by hand).
- ntf2_hf631gs_resp.ac: antechamber RESP fit (HF/6-31G* opt + MK ESP, g09, net charge -1),
  made by scripts/resp_mktop.sh.
