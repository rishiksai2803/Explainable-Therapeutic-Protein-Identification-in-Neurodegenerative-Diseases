import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def generate_high_res_table():
    # Configure matplotlib fonts for publication quality
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['text.antialiased'] = True

    # Read data from top_predicted_targets.csv
    csv_path = "top_predicted_targets.csv"
    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    df_top10 = df.head(10).copy()
    
    # Format exact values as in original dataset/image
    table_data = []
    for idx, row in df_top10.iterrows():
        table_data.append([
            str(row['Gene']),
            f"{row['Combined_Probability']:.4f}",
            f"{row['Composite_Priority_Score']:.4f}",
            str(row['Degree_Centrality']),
            str(int(row['Multi_Disease_Frequency'])),
            str(int(row['Reactome_Pathway_Count']))
        ])

    col_labels = ['Gene', 'Combined Prob', 'Priority Score', 'Degree Cent', 'Multi-Disease Freq', 'Reactome Pathways']

    # Set up figure dimensions (16 x 11 inches at 600 DPI = 9600 x 6600 px)
    fig_w, fig_h = 16, 11
    dpi_val = 600
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi_val)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.axis('off')

    # Card Outer Container (Rounded Corners, Soft Border)
    card_box = FancyBboxPatch(
        (0.015, 0.02), 0.97, 0.96,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        ec="#CBD5E1", fc="#FFFFFF", linewidth=1.5,
        transform=ax.transAxes, zorder=0
    )
    ax.add_patch(card_box)

    # Title
    title_text = "Top Prioritized Hub Candidates"
    ax.text(
        0.045, 0.92, title_text,
        transform=ax.transAxes,
        fontsize=24, fontweight='bold', color='#0F172A',
        ha='left', va='top', zorder=10
    )

    # Exact Column Width Ratios summing to 1.0
    col_widths = [0.10, 0.15, 0.15, 0.26, 0.18, 0.16]

    # Table Creation
    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        colWidths=col_widths,
        loc='center',
        cellLoc='center',
        bbox=[0.045, 0.06, 0.91, 0.79]
    )

    table.auto_set_font_size(False)

    # Styling colors
    header_bg = '#F1F5F9'        # Soft slate blue header background
    header_txt_color = '#0369A1'  # IEEE Cyan/Blue header text
    alt_row_bg = '#F8FAFC'       # Alternating row background
    border_color = '#E2E8F0'     # Gridline border

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_linewidth(1.0)
        cell.set_edgecolor(border_color)
        cell.set_zorder(10)
        
        if row_idx == 0:
            # Header Row
            cell.set_facecolor(header_bg)
            cell.get_text().set_color(header_txt_color)
            cell.get_text().set_weight('bold')
            cell.get_text().set_fontsize(13.5)
            cell.set_edgecolor('#CBD5E1')
            cell.set_linewidth(1.4)
        else:
            # Body Rows
            cell.get_text().set_color('#0F172A')
            cell.get_text().set_fontsize(12.5)
            
            # Highlight Gene Symbol in Column 0
            if col_idx == 0:
                cell.get_text().set_weight('bold')
                cell.get_text().set_color('#1E293B')
                
            # Row shading
            if row_idx % 2 == 0:
                cell.set_facecolor(alt_row_bg)
            else:
                cell.set_facecolor('#FFFFFF')

    plt.tight_layout()

    # Save to root table PNG
    out_root = "top_prioritized_hub_candidates_table.png"
    plt.savefig(out_root, dpi=dpi_val, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"Successfully generated 600 DPI table: {out_root}")

    out_dir = "high_res_paper_images"
    os.makedirs(out_dir, exist_ok=True)
    
    png_600 = os.path.join(out_dir, "Top_Prioritized_Hubs_Table_600DPI.png")
    png_300 = os.path.join(out_dir, "Top_Prioritized_Hubs_Table_300DPI.png")
    svg_path = os.path.join(out_dir, "Top_Prioritized_Hubs_Table_Vector.svg")
    pdf_path = os.path.join(out_dir, "Top_Prioritized_Hubs_Table_HighRes.pdf")

    plt.savefig(png_600, dpi=600, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig(png_300, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig(svg_path, format='svg', bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor=fig.get_facecolor())

    print("Saved high-resolution formats to high_res_paper_images.")
    plt.close()

if __name__ == "__main__":
    generate_high_res_table()
