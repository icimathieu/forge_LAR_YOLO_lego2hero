#!/bin/zsh
# Met le run en PAUSE proprement dès que k03 est uploadé + vérifié + nettoyé,
# c'est-à-dire AVANT que k02 ne démarre (demande de Mathieu, 28/07 16:35).
#
# Ordre des kills : babysitter D'ABORD (sinon il relancerait le run 60 s plus
# tard), puis le run, puis un éventuel worker de forge déjà lancé sur k02.
# Rien n'est perdu : le resume reprend au dossier près.
#
# REPRISE :  nohup caffeinate -i zsh scripts/tools/mono_regen_babysitter.sh >/dev/null 2>&1 & disown
cd "$(dirname "$0")/../.."
MARK=output/.mono_regen_done_mono_compact_k03
LOG=output/mono_regen.log

while [[ ! -f $MARK ]]; do
  # si le run ET le babysitter sont morts avant le marqueur, inutile d'attendre
  if ! pgrep -f "mono_regen_babysitter" >/dev/null && ! pgrep -f "mono_regen_matrix" >/dev/null; then
    echo "[pause] run déjà arrêté avant la fin de k03 — rien à faire" >> $LOG
    exit 0
  fi
  sleep 15
done

pkill -f mono_regen_babysitter
sleep 3
pkill -f "zsh scripts/tools/mono_regen_matrix.sh"
sleep 2
pkill -f "curriculum.py --inputs-glob output/wikiart_inputs_mono"   # worker k02 éventuel
echo "[pause $(date '+%d/%m %H:%M')] k03 terminé → run MIS EN PAUSE avant k02 (demande utilisateur)" >> $LOG
