def extraire_modele_et_grille(chemin):
    chemin = chemin.strip(' "')
    parties = chemin.split('/')
    
    # Structure CMIP6 standard : ['.', 'CMIP6', 'variable', 'Modèle', 'nom_fichier.nc']
    if len(parties) > 3:
        modele = parties[3]
        nom_fichier = parties[-1]
        
        # FILTRE : On ignore le fichier s'il ne contient pas la variante r1i1p1f1
        if 'r1i1p1f1' not in nom_fichier:
            return None, None
            
        # On détermine la grille en cherchant le tag dans le nom du fichier
        # Les fichiers CMIP6 utilisent souvent '_gn_' ou '_gr_'
        if '_gn_' in nom_fichier:
            grille = 'gn'
        elif '_gr_' in nom_fichier:
            grille = 'gr'
        else:
            grille = 'inconnue'
            
        return modele, grille
        
    return None, None

def modeles_en_commun(*chaines):
    ensembles_modeles = []
    
    for chaine in chaines:
        separateur = ',' if ',' in chaine else ' '
        modeles_valides = set()
        
        for p in chaine.split(separateur):
            if p.strip():
                modele, grille = extraire_modele_et_grille(p)
                # STRICT CONTRAINTE : On garde le modèle UNIQUEMENT si la grille est 'gn'
                if modele and grille == 'gn':
                    modeles_valides.add(modele)
                    
        ensembles_modeles.append(modeles_valides)
        
    if not ensembles_modeles:
        return []
        
    # Calculer l'intersection de TOUS les ensembles en même temps
    modeles_communs = set.intersection(*ensembles_modeles)
    
    return sorted(list(modeles_communs))