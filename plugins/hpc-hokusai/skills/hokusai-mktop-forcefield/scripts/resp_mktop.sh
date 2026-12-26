#!/bin/bash
# RESP charges + MKTOP OPLS-AA typing -> a GROMACS .itp, in one folder.
# The cheat sheet (bash_scripts/cheat_sheet.sh) made runnable and checked:
#   - net charge and multiplicity are arguments, also given to the RESP fit
#     (the cheat sheet hard-coded -nc 1 and left the fit at its default);
#   - charges come from the .ac itself (its -c wc -cf tmp wrote to tmp, then
#     read input.txt, and the next sed overwrote tmp);
#   - elements come from the input PDB's columns 77-78 (the cheat sheet took
#     the atom name's first letter: Cl -> C, Li -> L);
#   - MKTOP's output is cut by section name, not by fixed line counts;
#   - mktop.pl is given explicitly (not `locate | head -1`) and its
#     $gromacs_dir is checked;
#   - nothing is deleted except antechamber's scratch files.
#
# Usage:
#   resp_mktop.sh -i optimized_structure.pdb -n NTF -c -1 [-m 1] [-e 1] \
#       [-k "#b3lyp/6-311+g(2d,p) SCF=Tight Pop=MK iop(6/33=2) iop(6/42=6) iop(6/50=1) opt"] \
#       [-p 6] [-M 6GB] [-g g09] [-P params.json] -t /path/to/mktop.pl
# Needs: AmberTools (antechamber) on PATH or AMBERHOME, Gaussian (g09/g16),
# perl, python3. The input PDB must carry elements in columns 77-78
# (GaussView, Avogadro and Open Babel write them).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mult=1; eq=1; nproc=6; mem=6GB; gau=g09; params=""; mktop=""
route="#b3lyp/6-311+g(2d,p) SCF=Tight Pop=MK iop(6/33=2) iop(6/42=6) iop(6/50=1) opt"
while getopts "i:n:c:m:e:k:p:M:g:P:t:" o; do
  case $o in
    i) pdb=$OPTARG;; n) name=$OPTARG;; c) nc=$OPTARG;; m) mult=$OPTARG;; e) eq=$OPTARG;;
    k) route=$OPTARG;; p) nproc=$OPTARG;; M) mem=$OPTARG;; g) gau=$OPTARG;;
    P) params=$OPTARG;; t) mktop=$OPTARG;; *) exit 2;;
  esac
done
: "${pdb:?-i input PDB}" "${name:?-n molecule name (<= 5 chars)}" "${nc:?-c net charge}" "${mktop:?-t path to mktop.pl}"
[ -f "$mktop" ] || { echo "no mktop.pl at $mktop"; exit 1; }
gdir=$(sed -n 's/^\$gromacs_dir *= *"\(.*\)";.*/\1/p' "$mktop" | head -1)
[ -d "$gdir/oplsaa.ff" ] || { echo "mktop.pl's \$gromacs_dir ($gdir) has no oplsaa.ff: edit line 3 of $mktop"; exit 1; }
ac=antechamber; [ -n "${AMBERHOME:-}" ] && ac=$AMBERHOME/bin/antechamber
lname=$(echo "$name" | tr 'A-Z' 'a-z')

# 1. Gaussian input: optimise, then the MK ESP the RESP fit needs (gesp file)
$ac -i "$pdb" -fi pdb -o "$lname.com" -fo gcrt -gv 1 -nc "$nc" -m "$mult" \
    -gm "%mem=$mem" -gn "%nprocshared=$nproc" -gk "$route" -ge "$lname.gesp" -pf y
"$gau" < "$lname.com" > "$lname.log"
grep -q "Normal termination" "$lname.log" || { echo "Gaussian did not terminate normally: $lname.log"; exit 1; }
# 2. RESP fit to the ESP, at the same net charge
$ac -fi gesp -i "$lname.gesp" -fo ac -o "${lname}_resp.ac" -c resp -nc "$nc" -m "$mult" \
    -rn "$name" -eq "$eq" -pf y
# 3. MKTOP input (PDB with elements, space-separated charges), MKTOP, finish
python3 "$here/mktop_post.py" prepare --ac "${lname}_resp.ac" --elements "$pdb" \
    --resname "$name" --net-charge "$nc" --pdb mktop_in.pdb --crg "$lname.crg"
perl "$mktop" -i mktop_in.pdb -o mktop.top -c "$lname.crg" -ff opls -conect no > mktop.log
python3 "$here/mktop_post.py" finish --top mktop.top --name "$name" --net-charge "$nc" \
    ${params:+--params "$params"} --one-charge-group --itp "$lname.itp"
echo "wrote $lname.itp; read mktop.log's SPECIAL PARAMETERS list and the report above"
