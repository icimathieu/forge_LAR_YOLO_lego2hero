#!/bin/zsh
# Babysitter de la régénération mono — boucle de relance AUTOMATIQUE, détachée de
# Claude (même mécanisme que le run week-end). Toutes les 60 s :
#   - si le log contient "MONO REGEN TERMINÉ" → le babysitter s'arrête ;
#   - si mono_regen_matrix.sh ne tourne pas → relance (resume-total, log append).
# Lancement (détaché, survit à la fermeture de Claude — seul l'arrêt machine le tue) :
#   nohup caffeinate -i zsh scripts/tools/mono_regen_babysitter.sh >/dev/null 2>&1 & disown
# Arrêt manuel : pkill -f mono_regen_babysitter
cd "$(dirname "$0")/../.."
LOG=output/mono_regen.log
while true; do
  if grep -q "MONO REGEN TERMINÉ" $LOG 2>/dev/null; then
    echo "[babysitter $(date '+%d/%m %H:%M')] run terminé — arrêt du babysitter" >> $LOG
    exit 0
  fi
  if grep -q "^ABORT" $LOG 2>/dev/null; then
    echo "[babysitter $(date '+%d/%m %H:%M')] ABORT détecté — arrêt (intervention requise)" >> $LOG
    exit 1
  fi
  if ! pgrep -f "zsh scripts/tools/mono_regen_matrix.sh" >/dev/null; then
    echo "[babysitter $(date '+%d/%m %H:%M')] run absent → RELANCE (resume)" >> $LOG
    caffeinate -i zsh scripts/tools/mono_regen_matrix.sh >> $LOG 2>&1 &
  fi
  sleep 60
done
