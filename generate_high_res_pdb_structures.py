import os
import time
import numpy as np
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from PIL import Image, ImageEnhance

def create_pdb_html(pdb_id, pdb_file_path, html_output_path):
    with open(pdb_file_path, 'r', encoding='utf-8') as f:
        pdb_data = f.read()

    # Escape backslashes, backticks, dollar signs
    pdb_data_js = pdb_data.replace('\\', '\\\\').replace('`', '\\`').replace('$', '\\$')

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{pdb_id} Molecular Visualization</title>
    <script src="https://3dmol.org/build/3Dmol-min.js"></script>
    <style>
        html, body, #container {{
            width: 100%;
            height: 100%;
            margin: 0;
            padding: 0;
            overflow: hidden;
            background-color: #FFFFFF;
        }}
    </style>
</head>
<body>
    <div id="container"></div>
    <script>
        window.onload = function() {{
            let container = document.getElementById('container');
            let viewer = $3Dmol.createViewer(container, {{
                backgroundColor: "white",
                antialias: true
            }});

            let pdbData = `{pdb_data_js}`;
            viewer.addModel(pdbData, "pdb");
            
            // Clean high-quality cartoon ribbon with spectrum (N->C terminus rainbow) coloring
            viewer.setStyle({{}}, {{
                cartoon: {{
                    color: 'spectrum',
                    style: 'oval',
                    thickness: 0.4,
                    width: 1.2,
                    arrows: true
                }}
            }});
            
            viewer.zoomTo();
            viewer.zoom(0.65); // Zoom out to guarantee entire protein fits within viewport without clipping
            viewer.render();
            
            // Mark ready for screenshot
            window.isRendered = true;
        }};
    </script>
</body>
</html>
"""
    with open(html_output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

def auto_center_protein_image(img, target_size=(3600, 3600), margin_pct=0.12):
    """
    Finds the exact bounding box of the protein structure,
    crops it, scales it, and centers it perfectly on a pure white canvas.
    """
    img_rgb = img.convert('RGB')
    arr = np.array(img_rgb)
    
    # Non-white mask (background is white 255,255,255)
    mask = np.any(arr < 250, axis=2)
    coords = np.argwhere(mask)
    
    if len(coords) == 0:
        print("WARNING: No protein pixels detected!")
        return img

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # Crop tight bounding box around structure
    cropped = img_rgb.crop((x_min, y_min, x_max + 1, y_max + 1))
    
    w_crop, h_crop = cropped.size
    
    target_w, target_h = target_size
    max_w = int(target_w * (1.0 - 2 * margin_pct))
    max_h = int(target_h * (1.0 - 2 * margin_pct))

    scale = min(max_w / w_crop, max_h / h_crop)
    new_w = max(1, int(w_crop * scale))
    new_h = max(1, int(h_crop * scale))

    resized_cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Pure white canvas
    canvas = Image.new('RGB', target_size, (255, 255, 255))
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    
    canvas.paste(resized_cropped, (paste_x, paste_y))
    return canvas

def render_high_res_pdb_images():
    pdb_info = [
        {"gene": "SNCA", "pdb_id": "1XQ8", "pdb_path": "pdb_cache/1XQ8.pdb"},
        {"gene": "SOD1", "pdb_id": "1SPD", "pdb_path": "pdb_cache/1SPD.pdb"},
        {"gene": "APOE", "pdb_id": "1LE4", "pdb_path": "pdb_path/1LE4.pdb" if os.path.exists("pdb_path/1LE4.pdb") else "pdb_cache/1LE4.pdb"}
    ]

    out_dir = "high_res_paper_images"
    os.makedirs(out_dir, exist_ok=True)
    temp_dir = "scratch/pdb_htmls"
    os.makedirs(temp_dir, exist_ok=True)

    options = EdgeOptions()
    options.add_argument('--headless')
    options.add_argument('--disable-gpu')
    options.add_argument('--force-device-scale-factor=1.0')
    options.add_argument('--window-size=3600,3600')

    driver = webdriver.Edge(options=options)

    try:
        for info in pdb_info:
            gene = info["gene"]
            pdb_id = info["pdb_id"]
            pdb_path = info["pdb_path"]

            if not os.path.exists(pdb_path):
                print(f"ERROR: PDB file {pdb_path} missing.")
                continue

            html_file = os.path.join(temp_dir, f"{gene}_{pdb_id}.html")
            create_pdb_html(pdb_id, pdb_path, html_file)

            abs_html_path = os.path.abspath(html_file).replace('\\', '/')
            file_url = f"file:///{abs_html_path}"

            print(f"Rendering high-res 600 DPI 3D structure for {gene} ({pdb_id})...")
            driver.get(file_url)
            
            # Wait until rendered
            for _ in range(20):
                ready = driver.execute_script("return window.isRendered === true;")
                if ready:
                    break
                time.sleep(0.5)
            time.sleep(2) # Extra buffer for WebGL finish

            raw_screenshot_path = os.path.join(temp_dir, f"{gene}_raw.png")
            driver.save_screenshot(raw_screenshot_path)

            img_raw = Image.open(raw_screenshot_path)

            # Auto-center structure perfectly on 3600x3600 canvas with 12% margins
            img_centered = auto_center_protein_image(img_raw, target_size=(3600, 3600), margin_pct=0.12)

            # High contrast & edge sharpness
            enhancer_contrast = ImageEnhance.Contrast(img_centered)
            img_enhanced = enhancer_contrast.enhance(1.05)
            enhancer_sharpness = ImageEnhance.Sharpness(img_enhanced)
            img_final = enhancer_sharpness.enhance(1.10)

            # Save in root directory
            root_path = f"{gene}_{pdb_id}_PDB_Structure.png"
            img_final.save(root_path, dpi=(600, 600))

            # Save 600 DPI and 300 DPI copies in high_res_paper_images
            paper_600_path = os.path.join(out_dir, f"{gene}_{pdb_id}_600DPI.png")
            paper_300_path = os.path.join(out_dir, f"{gene}_{pdb_id}_300DPI.png")
            img_final.save(paper_600_path, dpi=(600, 600))
            
            img_300 = img_final.resize((1800, 1800), Image.Resampling.LANCZOS)
            img_300.save(paper_300_path, dpi=(300, 300))

            print(f"Successfully generated centered 600 DPI PDB structure image: {root_path}")

    finally:
        driver.quit()

if __name__ == "__main__":
    render_high_res_pdb_images()
