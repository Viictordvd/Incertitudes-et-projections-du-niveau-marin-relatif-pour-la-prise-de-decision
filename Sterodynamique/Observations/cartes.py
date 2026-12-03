import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as colors
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.patches as patches
import matplotlib.lines as mlines


def tracer_carte_grille_soda(lons, lats, extent, titre, pixels=None, point_interet=None, label_pixels="Zone d'étude"):
    plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # Fond de carte
    ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor='lightgray', zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=1.5, edgecolor='black', zorder=3)
    ax.add_feature(cfeature.OCEAN.with_scale('10m'), facecolor='lightblue', alpha=0.4, zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale('10m'), linewidth=1, edgecolor='gray', linestyle='--', zorder=3)
    
    # Normalisation et tri
    lons_180 = np.sort(((np.asarray(lons) + 180) % 360) - 180)
    lats_arr = np.sort(np.asarray(lats))

    # Sélection zone zoomée
    lon_min_z, lon_max_z = extent[0] - 2, extent[1] + 2
    lat_min_z, lat_max_z = extent[2] - 2, extent[3] + 2

    lons_zoom = lons_180[(lons_180 >= lon_min_z) & (lons_180 <= lon_max_z)]
    lats_zoom = lats_arr[(lats_arr >= lat_min_z) & (lats_arr <= lat_max_z)]

    for lon in lons_zoom:
        ax.plot([lon, lon], [lat_min_z, lat_max_z], color='red', linestyle='-', linewidth=0.8, transform=ccrs.PlateCarree(), alpha=0.5, zorder=2)
    for lat in lats_zoom:
        ax.plot([lon_min_z, lon_max_z], [lat, lat], color='red', linestyle='-', linewidth=0.8, transform=ccrs.PlateCarree(), alpha=0.5, zorder=2)

    # Liste des éléments pour la légende
    legend_handles = []

    # Mise en valeur des pixels (carrés de 0.5° x 0.5° centrés sur [lat, lon])
    if pixels is not None and len(pixels) > 0:
        taille_pixel = 0.5
        demi_pas = taille_pixel / 2.0  # 0.25°
        
        for p_lat, p_lon in pixels:
            p_lon_norm = ((p_lon + 180) % 360) - 180
            x0 = p_lon_norm - demi_pas
            y0 = p_lat - demi_pas
            
            rect = patches.Rectangle(
                (x0, y0), taille_pixel, taille_pixel,
                facecolor='orange', edgecolor='darkorange',
                linewidth=1.5, alpha=0.6,
                transform=ccrs.PlateCarree(), zorder=2.5
            )
            ax.add_patch(rect)
            
        # Ajout du carré orange à la légende
        legend_handles.append(
            patches.Patch(facecolor='orange', edgecolor='darkorange', alpha=0.6, linewidth=1.5, label=label_pixels)
        )
            
    # Point d'intérêt
    if point_interet:
        lon_p, lat_p = point_interet['lon'], point_interet['lat']
        ax.plot(lon_p, lat_p, marker='o', color='darkred', markersize=8, transform=ccrs.PlateCarree(), zorder=4)
        ax.text(lon_p + 0.05, lat_p + 0.02, point_interet['nom'], color='black', 
                weight='bold', fontsize=12, transform=ccrs.PlateCarree(), zorder=4)
        
        # Ajout du marqueur à la légende
        legend_handles.append(
            mlines.Line2D([], [], color='darkred', marker='o', linestyle='None', markersize=8, label=point_interet['nom'])
        )
        
    # Affichage de la légende (zorder élevé pour passer au-dessus des éléments de la carte)
    leg = ax.legend(handles=legend_handles, loc='upper left', frameon=True, facecolor='white', framealpha=0.9, fontsize=11)
    leg.set_zorder(5)

    gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(), linestyle=':', color='black', alpha=0.2)
    gl.top_labels = False
    gl.right_labels = False
    
    plt.title(titre, fontsize=14, pad=20)
    plt.show()

def tracer_deux_cartes_pval_pixels(pixels_coords, p_vals_u, p_vals_v, extent, titre_general, lats, lons, point_interet = None):
    """Trace deux cartes côte à côte coloriant uniquement une liste de pixels

    spécifiques selon leurs p-valeurs (U et V).
    """
    # 1. Extraction des coordonnées X (longitude) et Y (latitude) de la liste
    lats_list = np.array([p[0] for p in pixels_coords])
    lons_list = np.array([p[1] for p in pixels_coords])

    # 2. Configuration de la figure avec 2 sous-graphiques (côte à côte)
    fig, axes = plt.subplots(1,2,figsize=(18, 9),subplot_kw={"projection": ccrs.PlateCarree()},sharey=True,)

    # Palette de couleurs discrète centrée sur le seuil 0.05
    cmap = plt.get_cmap("RdYlBu_r")
    bounds = [0, 0.01, 0.05, 0.1, 0.5, 1.0]
    norm = colors.BoundaryNorm(bounds, cmap.N)

    grille_lons = np.arange(np.floor(extent[0]) - 1, np.ceil(extent[1]) + 1, 0.5)
    grille_lats = np.arange(np.floor(extent[2]) - 1, np.ceil(extent[3]) + 1, 0.5)

    # Configuration commune pour les deux cartes
    for i, (ax, p_vals, comp_name) in enumerate(zip([axes[0], axes[1]], [p_vals_u, p_vals_v], ["Zonal U", "Méridional V"])):
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        # Habillage Cartopy détaillé à 10m
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="lightgray", zorder=1)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"),linewidth=1.5,edgecolor="black",zorder=3,)
        ax.add_feature(cfeature.OCEAN.with_scale("10m"),facecolor="lightblue",alpha=0.3,zorder=0,)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"),linewidth=1,edgecolor="gray",linestyle="--",zorder=3,)

        # Tracé des pixels sous forme de marqueurs carrés colorés (s=350 contrôle la taille)
        im = ax.scatter(lons_list,lats_list,c=p_vals,cmap=cmap,norm=norm,marker="s",s=600,edgecolors="black",linewidths=0.5,transform=ccrs.PlateCarree(),zorder=2,)

        ax.set_title(f"Significativité - Vent {comp_name}",fontsize=13,fontweight="bold",)

         # 3. Normalisation des longitudes entre -180 et 180 et tri
        lons_180 = np.sort(((np.asarray(lons) + 180) % 360) - 180)
        lats_arr = np.asarray(lats)

        # Sélection des lignes dans la zone élargie de 2 degrés
        lon_min_z, lon_max_z = extent[0] - 2, extent[1] + 2
        lat_min_z, lat_max_z = extent[2] - 2, extent[3] + 2

        lons_zoom = lons_180[(lons_180 >= lon_min_z) & (lons_180 <= lon_max_z)]
        lats_zoom = lats_arr[(lats_arr >= lat_min_z) & (lats_arr <= lat_max_z)]

        # Tracé des méridiens (bornés à la latitude du zoom pour éviter les artefacts)
        for lon in lons_zoom:
            ax.plot([lon, lon],[lat_min_z, lat_max_z],color='red',linestyle='-',linewidth=0.8,transform=ccrs.PlateCarree(),alpha=0.7,zorder=2,)

        # Tracé des parallèles (bornés à la longitude du zoom pour éviter le bouclage à 0°/180°)
        for lat in lats_zoom:
            ax.plot([lon_min_z, lon_max_z],[lat, lat],color='red',linestyle='-',linewidth=0.8,transform=ccrs.PlateCarree(),alpha=0.7,zorder=2,)
        
        gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(), linestyle=':', color='black', alpha=0.2)
        gl.top_labels = False
        gl.right_labels = False

        if point_interet:
            lon_p, lat_p = point_interet['lon'], point_interet['lat']
            ax.plot(lon_p, lat_p, marker='o', color='darkred', markersize=8, transform=ccrs.PlateCarree(), zorder=4)
            ax.text(lon_p + 0.05, lat_p + 0.02, point_interet['nom'], color='black', 
                    weight='bold', fontsize=12, transform=ccrs.PlateCarree(), zorder=4)

    # 3. Barre de couleur commune positionnée en bas
    cbar_ax = fig.add_axes([0.2, 0.08, 0.6, 0.03])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="p-valeur")
    cbar.set_ticks([0, 0.01, 0.05, 0.1, 0.5, 1.0])
    cbar.ax.set_xticklabels(["0", "0.01", "0.05 (Seuil)", "0.1", "0.5", "1.0"], fontsize=10)

    plt.suptitle(titre_general, fontsize=15, fontweight="bold", y=0.96)
    plt.subplots_adjust(bottom=0.15, wspace=0.05)

    plt.show()

def tracer_une_carte_r2_pixels(pixels_coords, r2_values, extent, titre_general, lats, lons, point_interet = None):
    """
    Trace une seule carte coloriant uniquement une liste de pixels spécifiques 
    selon leurs valeurs de R² (Coefficient de détermination).
    """
    # 1. Extraction des coordonnées X (longitude) et Y (latitude)
    lats_list = np.array([p[0] for p in pixels_coords])
    lons_list = np.array([p[1] for p in pixels_coords])
    
    # 2. Configuration de la figure avec 1 seul sous-graphique
    fig, ax = plt.subplots(1, 1, figsize=(12, 9), subplot_kw={"projection": ccrs.PlateCarree()})
    
    # Palette de couleurs continue adaptée pour le R² (0 à 1)
    cmap = plt.get_cmap("plasma") 
    norm = colors.Normalize(vmin=0.0, vmax=1.0)
    
    # Configuration de l'étendue de la carte
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # Habillage Cartopy détaillé à 10m
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="lightgray", zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=1.5, edgecolor="black", zorder=3)
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="lightblue", alpha=0.3, zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=1, edgecolor="gray", linestyle="--", zorder=3)
    
    # Tracé des pixels sous forme de marqueurs carrés colorés selon le R²
    im = ax.scatter(
        lons_list,
        lats_list,
        c=r2_values,
        cmap=cmap,
        norm=norm,
        marker="s",
        s=600,
        edgecolors="black",
        linewidths=0.5,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    
     # 3. Normalisation des longitudes entre -180 et 180 et tri
    lons_180 = np.sort(((np.asarray(lons) + 180) % 360) - 180)
    lats_arr = np.asarray(lats)

    # Sélection des lignes dans la zone élargie de 2 degrés
    lon_min_z, lon_max_z = extent[0] - 2, extent[1] + 2
    lat_min_z, lat_max_z = extent[2] - 2, extent[3] + 2

    lons_zoom = lons_180[(lons_180 >= lon_min_z) & (lons_180 <= lon_max_z)]
    lats_zoom = lats_arr[(lats_arr >= lat_min_z) & (lats_arr <= lat_max_z)]

    # Tracé des méridiens (bornés à la latitude du zoom pour éviter les artefacts)
    for lon in lons_zoom:
        ax.plot([lon, lon],[lat_min_z, lat_max_z],color='red',linestyle='-',linewidth=0.8,transform=ccrs.PlateCarree(),alpha=0.7,zorder=2,)

    # Tracé des parallèles (bornés à la longitude du zoom pour éviter le bouclage à 0°/180°)
    for lat in lats_zoom:
        ax.plot([lon_min_z, lon_max_z],[lat, lat],color='red',linestyle='-',linewidth=0.8,transform=ccrs.PlateCarree(),alpha=0.7,zorder=2,)
    
    gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(), linestyle=':', color='black', alpha=0.2)
    gl.top_labels = False
    gl.right_labels = False
    
    if point_interet:
            lon_p, lat_p = point_interet['lon'], point_interet['lat']
            ax.plot(lon_p, lat_p, marker='o', color='darkred', markersize=8, transform=ccrs.PlateCarree(), zorder=4)
            ax.text(lon_p + 0.05, lat_p + 0.02, point_interet['nom'], color='black', 
                    weight='bold', fontsize=12, transform=ccrs.PlateCarree(), zorder=4)
    
    # 3. Barre de couleur en bas
    cbar_ax = fig.add_axes([0.2, 0.08, 0.6, 0.03])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Coefficient de détermination ($R^2$)")
    
    # Titre principal
    plt.suptitle(titre_general, fontsize=15, fontweight="bold", y=0.96)
    plt.subplots_adjust(bottom=0.15)
    
    plt.show()

def plot_ssh_pixels_and_mean(soda_year,ssh, years, titre = "Évolution de la SSH annuelle corrigée par pixel et moyenne de la zone (Pays-Bas)"):
    plt.figure(figsize=(12, 6))
    for p in range((soda_year*1000).sizes['pixel']):
        plt.plot(
            years,
            (soda_year*1000).isel(pixel=p), 
            color='gray', 
            alpha=0.3, 
            linewidth=1,
            label='Pixels individuels' if p == 0 else "" # Label unique pour la légende
        )

    # Tracé de la trajectoire moyenne (ligne épaisse et colorée)
    plt.plot(
        years, 
        (ssh), 
        color='red', 
        linewidth=3, 
        label='Trajectoire moyenne de la zone'
    )

    # Habillage du graphique
    plt.title(titre, fontsize=13, fontweight='bold')
    plt.xlabel("Temps [yr]", fontsize=14)
    plt.ylabel("SSH corrigée [mm]", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='best')

    plt.show()