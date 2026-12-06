
"""Fonctions communes aux notebooks du projet MM-CTR :
lancement du DIN de FuxiCTR, lecture des journaux d'entraînement, fichiers de soumission."""
import os, re, sys, glob, json, time, shutil, signal, subprocess, zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

REPO = '/content/WWW2025_MMCTR_Challenge'
MOTIFS = ('Loading datasets', 'Start training', '[Metrics]', 'Early stop', 'Best', 'Validation',
          'Error', 'Traceback', 'Exception', 'out of memory', 'Killed')
COLONNES_UTILES = ('user_id', 'item_id', 'hist_seq', 'likes_level', 'views_level', 'label')


def alleger_donnees(source, cible):
    """Copie de train, valid et test sans les colonnes inutilisées par le modèle (timestamp, hist_seq_ts)."""
    import pyarrow.parquet as pq
    os.makedirs(cible, exist_ok=True)
    for nom in ('train', 'valid', 'test_unlabeled'):
        sortie = f'{cible}/{nom}.parquet'
        if os.path.exists(sortie):
            continue
        src = pq.ParquetFile(f'{source}/{nom}.parquet')
        cols = [c for c in src.schema_arrow.names if c in COLONNES_UTILES]
        writer = None
        for batch in src.iter_batches(batch_size=200_000, columns=cols):
            if writer is None:
                writer = pq.ParquetWriter(sortie, batch.schema)
            writer.write_batch(batch)
        writer.close()
    if not os.path.exists(f'{cible}/item_info.parquet'):
        shutil.copy(f'{source}/item_info.parquet', f'{cible}/item_info.parquet')
    return cible


def relier_donnees(dossier):
    """Redirige data/MicroLens_1M_x2 du dépôt du baseline vers `dossier`."""
    os.makedirs(f'{REPO}/data', exist_ok=True)
    lien = f'{REPO}/data/MicroLens_1M_x2'
    if os.path.lexists(lien):
        os.remove(lien)
    os.symlink(dossier, lien)
    return os.path.realpath(lien)


def creer_config(nom, espace):
    """Copie la configuration officielle en remplaçant la grille de recherche par `espace` (dict de listes)."""
    cfg = yaml.safe_load(open(f'{REPO}/config/DIN_microlens_mmctr_tuner_config_01.yaml'))
    cfg['tuner_space'] = {**cfg['tuner_space'], **espace}
    with open(f'{REPO}/config/{nom}.yaml', 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    shutil.rmtree(f'{REPO}/config/{nom}', ignore_errors=True)
    return cfg['tuner_space']


def preparer_config(nom):
    """Génère config/<nom>/ (une configuration par combinaison de la grille) sans lancer d'entraînement."""
    cfg_dir = f'{REPO}/config/{nom}'
    if os.path.exists(f'{cfg_dir}/model_config.yaml'):
        return cfg_dir
    code = f"from fuxictr import autotuner; autotuner.enumerate_params('config/{nom}.yaml')"
    subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True)
    if not os.path.exists(f'{cfg_dir}/model_config.yaml'):
        # repli : le script de grille énumère les configurations, puis on l'arrête avant l'entraînement
        p = subprocess.Popen([sys.executable, 'run_param_tuner.py', '--config', f'config/{nom}.yaml', '--gpu', '0'],
                             cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(180):
            if os.path.exists(f'{cfg_dir}/model_config.yaml'):
                break
            time.sleep(1)
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(3)
    assert os.path.exists(f'{cfg_dir}/model_config.yaml'), "Les configurations de la grille n'ont pas été générées."
    return cfg_dir


def lancer_din(nom, res_dir, relancer=False):
    """Entraîne le DIN pour chaque combinaison de la grille `nom`, ou recharge les résultats déjà sauvegardés sur Drive."""
    import psutil
    os.makedirs(res_dir, exist_ok=True)
    log_local = f'/content/{nom}_log.txt'
    log_drive = f'{res_dir}/log.txt'
    csv_drive = glob.glob(f'{res_dir}/{nom}.csv')
    if (not relancer) and os.path.exists(log_drive) and csv_drive:
        print("Résultats déjà présents sur Drive : rechargés sans relancer l'entraînement.\n")
        shutil.copy(log_drive, log_local)
        for f in csv_drive:
            shutil.copy(f, REPO)
        for ligne in open(log_local).read().splitlines():
            if any(m in ligne for m in MOTIFS):
                print(ligne.strip()[:220])
        return {'reprise': True, 'log': log_local, 'code': 0}

    for motif in ('run_expid.py', 'run_param_tuner.py'):
        subprocess.run(['pkill', '-f', motif])
    time.sleep(2)
    cfg_dir = preparer_config(nom)
    expids = [k for k in yaml.safe_load(open(f'{cfg_dir}/model_config.yaml')) if k != 'Base']
    mem = psutil.virtual_memory()
    print('Expériences à lancer :', expids)
    print(f'Mémoire disponible : {mem.available / 1e9:.1f} Go sur {mem.total / 1e9:.1f} Go')

    open(log_local, 'w').close()
    debut_total, code = time.time(), 0
    for expid in expids:
        debut = time.time()
        cmd = [sys.executable, '-u', 'run_expid.py', '--config', f'config/{nom}', '--expid', expid, '--gpu', '0']
        print(f'\n=== {expid} ===')
        with open(log_local, 'a') as journal:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for ligne in proc.stdout:
                journal.write(ligne)
                if any(m in ligne for m in MOTIFS):
                    print(ligne.rstrip()[:220])
            proc.wait()
        code = proc.returncode
        print(f'Code de retour : {code} | durée : {(time.time() - debut) / 60:.1f} min')
        if code != 0:
            if code == -9:
                print('Le processus a été tué par le système (-9) : mémoire insuffisante.')
            print(''.join(open(log_local).readlines()[-40:]))
            break
    if code == 0:
        shutil.copy(log_local, log_drive)
        for f in glob.glob(f'{REPO}/{nom}.csv'):
            shutil.copy(f, res_dir)
        os.makedirs(f'{res_dir}/checkpoints', exist_ok=True)
        for m in glob.glob(f'{REPO}/checkpoints/**/*.model', recursive=True):
            if os.path.getmtime(m) >= debut_total:
                shutil.copy(m, f'{res_dir}/checkpoints/')
    return {'reprise': False, 'log': log_local, 'code': code}


def lire_journal(chemin):
    """AUC de validation et perte d'entraînement par époque, durée et nombre de paramètres, lus dans un journal FuxiCTR."""
    lignes = open(chemin).read().splitlines()
    auc = [float(m.group(1)) for l in lignes for m in [re.search(r'\[Metrics\] AUC: ([0-9.]+)\s*$', l)] if m]
    perte = [float(m.group(1)) for l in lignes for m in [re.search(r'Train loss: ([0-9.]+)', l)] if m]
    texte = '\n'.join(lignes)
    n_param = re.search(r'Total number of parameters: (\d+)', texte)

    def instant(motif):
        for l in lignes:
            if motif in l:
                m = re.search(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+', l)
                if m:
                    return datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
    t0, t1 = instant('Start training'), instant('Training finished')
    return {'auc': auc, 'perte': perte,
            'duree_min': (t1 - t0).total_seconds() / 60 if t0 and t1 else float('nan'),
            'n_param': int(n_param.group(1)) if n_param else None}


def lire_resultats(nom, dossier=None):
    """Tableau des AUC et logloss de validation de chaque expérience de la grille `nom`."""
    lignes = []
    for chemin in glob.glob(f'{dossier or REPO}/{nom}.csv'):
        for l in open(chemin):
            m = re.search(r'\[exp_id\] (\S+?),.*\[val\] (.*)$', l.strip())
            if m:
                auc = re.search(r'AUC: ([0-9.]+)', m.group(2))
                ll = re.search(r'logloss: ([0-9.]+)', m.group(2))
                lignes.append({'exp_id': m.group(1),
                               'AUC valid': float(auc.group(1)) if auc else np.nan,
                               'logloss valid': float(ll.group(1)) if ll else np.nan})
    if not lignes:
        raise RuntimeError(f'Aucun résultat trouvé pour {nom} : voir la fin du journal d\'entraînement.')
    df = pd.DataFrame(lignes).drop_duplicates('exp_id', keep='last')
    return df.sort_values('AUC valid', ascending=False).reset_index(drop=True)


def predire(nom, expid, res_dir, relancer=False):
    """Prédictions sur le test du modèle `expid` (script officiel prediction.py), colonne renommée en Task1&2."""
    brut_drive = f'{res_dir}/prediction_brute.csv'
    if os.path.exists(brut_drive) and not relancer:
        sub = pd.read_csv(brut_drive)
        print('Prédictions déjà générées : rechargées depuis Drive.')
    else:
        preparer_config(nom)
        os.makedirs(f'{REPO}/checkpoints/MicroLens_1M_x2', exist_ok=True)
        for f in glob.glob(f'{res_dir}/checkpoints/*.model'):
            cible = f'{REPO}/checkpoints/MicroLens_1M_x2/{os.path.basename(f)}'
            if not os.path.exists(cible):
                shutil.copy(f, cible)
        r = subprocess.run([sys.executable, 'prediction.py', '--config', f'config/{nom}', '--expid', expid, '--gpu', '0'],
                           cwd=REPO, capture_output=True, text=True)
        print('Code de retour :', r.returncode)
        utiles = [l for l in (r.stdout + r.stderr).splitlines()
                  if any(k in l for k in ('Test samples', 'Writing results', 'All done', 'Error', 'Traceback'))]
        print('\n'.join(utiles))
        sub = pd.read_csv(f'{REPO}/submission/prediction.csv')
        sub.to_csv(brut_drive, index=False)
    return sub.rename(columns={'Task1': 'Task1&2'})


def ecrire_soumission(sub, dossier, nom_zip, n_test):
    """Vérifie le format attendu par le portail, puis écrit prediction.csv et son archive zip."""
    os.makedirs(dossier, exist_ok=True)
    verifs = {
        'colonnes ID, Task1&2': sub.columns.tolist() == ['ID', 'Task1&2'],
        f'{n_test:,} lignes (autant que le test)': len(sub) == n_test,
        "ID de 0 à n-1 dans l'ordre": bool((sub['ID'].to_numpy() == np.arange(n_test)).all()),
        'aucune valeur manquante': not sub['Task1&2'].isna().any(),
        'probabilités dans [0, 1]': bool(sub['Task1&2'].between(0, 1).all()),
    }
    for nom, ok in verifs.items():
        print(('OK  ' if ok else 'ERREUR  ') + nom)
    assert all(verifs.values()), 'Le fichier de soumission ne respecte pas le format attendu.'
    chemin_csv = f'{dossier}/prediction.csv'
    sub.to_csv(chemin_csv, index=False)
    chemin_zip = f'{dossier}/{nom_zip}'
    with zipfile.ZipFile(chemin_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(chemin_csv, 'prediction.csv')
    return chemin_zip


def ecrire_item_info(E_new, source, cible, slim):
    """Écrit item_info.parquet avec les nouveaux embeddings (schéma exact de l'original) dans `cible`,
    relie les fichiers allégés de `slim` et vérifie la conformité au format du challenge."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(cible, exist_ok=True)
    info = pd.read_parquet(f'{source}/item_info.parquet')
    schema_origine = pq.read_schema(f'{source}/item_info.parquet')
    type_valeur = schema_origine.field('item_emb_d128').type.value_type
    info_new = info.copy()
    info_new['item_emb_d128'] = list(E_new.astype(type_valeur.to_pandas_dtype()))
    table = pa.Table.from_pandas(info_new, schema=schema_origine, preserve_index=False)
    pq.write_table(table, f'{cible}/item_info.parquet')
    for nom in ('train', 'valid', 'test_unlabeled'):
        lien = f'{cible}/{nom}.parquet'
        if not os.path.lexists(lien):
            os.symlink(f'{slim}/{nom}.parquet', lien)

    verif = pd.read_parquet(f'{cible}/item_info.parquet')
    Ev = np.stack(verif['item_emb_d128'].to_numpy())
    E_orig = np.stack(info['item_emb_d128'].to_numpy())
    controles = {
        "mêmes colonnes que item_info d'origine": verif.columns.tolist() == info.columns.tolist(),
        'mêmes types vus par pandas (colonnes et embeddings)':
            verif.dtypes.astype(str).tolist() == info.dtypes.astype(str).tolist() and Ev.dtype == E_orig.dtype,
        f'forme {len(info)} × 128': Ev.shape == (len(info), 128),
        'ligne 0 (padding) nulle': bool((Ev[0] == 0).all()),
        'mêmes item_id dans le même ordre': bool((verif['item_id'].to_numpy() == info['item_id'].to_numpy()).all()),
        'item_tags inchangés': bool((np.stack(verif['item_tags'].to_numpy()) == np.stack(info['item_tags'].to_numpy())).all()),
        'aucune valeur non finie': bool(np.isfinite(Ev).all()),
    }
    for nom, ok in controles.items():
        print(('OK  ' if ok else 'ERREUR  ') + nom)
    assert all(controles.values()), "item_info.parquet ne respecte pas le format attendu."
    normes = np.linalg.norm(Ev[1:], axis=1)
    print(f'Normes des embeddings écrits : médiane {np.median(normes):.2f}, min {normes.min():.2f}, max {normes.max():.2f}')
    return controles
