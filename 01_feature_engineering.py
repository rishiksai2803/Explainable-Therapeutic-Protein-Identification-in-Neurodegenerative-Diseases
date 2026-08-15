import os
import gzip
import pandas as pd
import numpy as np
import requests
import networkx as nx

# 1. Configuration for file paths
DISEASE_FILES = {
    "Alzheimers": "search_result_C0002395.tsv",
    "Parkinsons": "search_result_C0030567.tsv",
    "ALS": "search_result_C0002736.tsv"
}

DISEASES_DB_FILE = "human_disease_integrated_full.tsv"
STRING_INFO_FILE = "9606.protein.info.v12.0.txt.gz"
STRING_LINKS_FILE = "9606.protein.links.detailed.v12.0.txt.gz"
REACTOME_FILE = "UniProt2Reactome_All_Levels.txt.txt"
GO_OBO_FILE = "go-basic.obo"

GSE_FILES = {
    "AD": ("GSE5281_series_matrix.txt.gz", "GPL570"),
    "PD": ("GSE7621_series_matrix.txt.gz", "GPL570"),
    "ALS": ("GSE112680_series_matrix.txt.gz", "GPL10558")
}

# 1. DisGeNET Biological Features and Focus Gene List
def process_biological_features():
    print("\n--- STEP 1: Processing DisGeNET Biological Features ---")
    all_data = []

    for disease, filename in DISEASE_FILES.items():
        if not os.path.exists(filename):
            print(f"ERROR: {filename} not found. Ensure it is extracted.")
            return None, None

        print(f"Loading {disease} data from {filename}...")
        df = pd.read_csv(filename, sep='\t')
        
        # Take top 100 genes per disease
        df = df.sort_values(by='score', ascending=False).head(100)

        for _, row in df.iterrows():
            all_data.append({
                "Gene": row['Gene'],
                "Disease": disease,
                "Association_Score": row['score']
            })

    genes_df = pd.DataFrame(all_data)

    # DisGeNET AD, PD, ALS individual scores
    ad_scores = genes_df[genes_df['Disease'] == 'Alzheimers'].groupby('Gene')['Association_Score'].max().rename('DisGeNET_AD_Score')
    pd_scores = genes_df[genes_df['Disease'] == 'Parkinsons'].groupby('Gene')['Association_Score'].max().rename('DisGeNET_PD_Score')
    als_scores = genes_df[genes_df['Disease'] == 'ALS'].groupby('Gene')['Association_Score'].max().rename('DisGeNET_ALS_Score')

    # Multi-disease occurrence frequency
    multi_disease = genes_df.groupby('Gene')['Disease'].nunique().rename('Multi_Disease_Frequency')

    # Max score across diseases
    max_scores = genes_df.groupby('Gene')['Association_Score'].max().rename('Max_DisGeNET_Score')

    # Merge everything
    bio_features = pd.DataFrame(index=genes_df['Gene'].unique())
    bio_features = bio_features.join(ad_scores, how='left').join(pd_scores, how='left').join(als_scores, how='left')
    bio_features = bio_features.join(multi_disease, how='left').join(max_scores, how='left')
    bio_features.fillna(0, inplace=True)
    bio_features.reset_index(inplace=True)
    bio_features.rename(columns={'index': 'Gene'}, inplace=True)

    print(f"Extracted {len(bio_features)} unique target genes/proteins from DisGeNET.")
    return bio_features, list(bio_features['Gene'])

# 2. MyGene.info Batch Queries
def query_mygene_info(gene_list):
    print("\n--- STEP 2: Querying MyGene.info API for UniProt & GO annotations ---")
    url = "https://mygene.info/v3/query"
    
    # We do a batch query
    headers = {'content-type': 'application/x-www-form-urlencoded'}
    data = {
        "q": ",".join(gene_list),
        "scopes": "symbol",
        "fields": "uniprot,go",
        "species": "human",
        "size": 1000
    }
    
    response = requests.post(url, data=data, headers=headers)
    if response.status_code != 200:
        print(f"MyGene API Error: {response.status_code}")
        return {}

    results = response.json()
    gene_map = {}
    
    for hit in results:
        query_gene = hit.get('query')
        if not query_gene:
            continue
        
        # Resolve UniProt ID
        uniprot_info = hit.get('uniprot', {})
        uniprot_id = None
        if 'Swiss-Prot' in uniprot_info:
            sp = uniprot_info['Swiss-Prot']
            uniprot_id = sp[0] if isinstance(sp, list) else sp
        elif 'TrEMBL' in uniprot_info:
            tr = uniprot_info['TrEMBL']
            uniprot_id = tr[0] if isinstance(tr, list) else tr
            
        # Resolve GO annotations
        go_info = hit.get('go', {})
        bp_terms = [t['id'] for t in go_info.get('BP', []) if 'id' in t] if isinstance(go_info.get('BP'), list) else ([go_info.get('BP', {}).get('id')] if go_info.get('BP', {}).get('id') else [])
        mf_terms = [t['id'] for t in go_info.get('MF', []) if 'id' in t] if isinstance(go_info.get('MF'), list) else ([go_info.get('MF', {}).get('id')] if go_info.get('MF', {}).get('id') else [])
        cc_terms = [t['id'] for t in go_info.get('CC', []) if 'id' in t] if isinstance(go_info.get('CC'), list) else ([go_info.get('CC', {}).get('id')] if go_info.get('CC', {}).get('id') else [])
        
        gene_map[query_gene] = {
            "uniprot_id": uniprot_id,
            "go_bp": bp_terms,
            "go_mf": mf_terms,
            "go_cc": cc_terms
        }
    
    print(f"Resolved annotations for {len(gene_map)} genes.")
    return gene_map

# 3. DISEASES database parsing
def process_diseases_database(gene_list):
    print("\n--- STEP 3: Processing DISEASES database (JensenLab) ---")
    if not os.path.exists(DISEASES_DB_FILE):
        print(f"ERROR: {DISEASES_DB_FILE} not found. Skipping DISEASES features.")
        return pd.DataFrame(columns=['Gene', 'DISEASES_AD_Score', 'DISEASES_PD_Score', 'DISEASES_ALS_Score'])

    gene_set = set(gene_list)
    diseases_features = {gene: {"DISEASES_AD_Score": 0.0, "DISEASES_PD_Score": 0.0, "DISEASES_ALS_Score": 0.0} for gene in gene_list}

    print(f"Streaming {DISEASES_DB_FILE} to extract target gene-disease scores...")
    count = 0
    with open(DISEASES_DB_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            count += 1
            if count % 2000000 == 0:
                print(f"  Processed {count} lines...")
            parts = line.strip().split('\t')
            if len(parts) >= 5:
                # Column 1 (index 1) is the Gene Symbol (e.g. APOE), Column 0 is Ensembl Protein ID
                gene = parts[1]
                if gene in gene_set:
                    doid = parts[2]
                    score = float(parts[4])
                    if doid == 'DOID:10652': # Alzheimer's
                        diseases_features[gene]["DISEASES_AD_Score"] = max(diseases_features[gene]["DISEASES_AD_Score"], score)
                    elif doid == 'DOID:14330': # Parkinson's
                        diseases_features[gene]["DISEASES_PD_Score"] = max(diseases_features[gene]["DISEASES_PD_Score"], score)
                    elif doid == 'DOID:332': # ALS
                        diseases_features[gene]["DISEASES_ALS_Score"] = max(diseases_features[gene]["DISEASES_ALS_Score"], score)
                        
    # Convert to DataFrame
    df_data = []
    for g, scores in diseases_features.items():
        df_data.append({
            "Gene": g,
            "DISEASES_AD_Score": scores["DISEASES_AD_Score"],
            "DISEASES_PD_Score": scores["DISEASES_PD_Score"],
            "DISEASES_ALS_Score": scores["DISEASES_ALS_Score"]
        })
        
    print("DISEASES features processed.")
    return pd.DataFrame(df_data)

# 4. Local STRING PPI Network Analysis
def process_local_string_ppi(gene_list):
    print("\n--- STEP 4: Processing Local STRING PPI Network ---")
    if not os.path.exists(STRING_INFO_FILE) or not os.path.exists(STRING_LINKS_FILE):
        print("ERROR: STRING files not found. Skipping PPI network topological features.")
        return pd.DataFrame(columns=['Gene', 'Degree_Centrality', 'Betweenness_Centrality', 'Closeness_Centrality', 'Clustering_Coefficient'])

    gene_set = set(gene_list)

    # 4.1 Map gene symbols to STRING ENSP IDs
    print(f"Reading STRING protein info from {STRING_INFO_FILE}...")
    ensp_to_gene = {}
    gene_to_ensp = {}
    with gzip.open(STRING_INFO_FILE, 'rt', encoding='utf-8', errors='ignore') as f:
        # skip header
        header = f.readline()
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                ensp = parts[0]
                pref_name = parts[1]
                if pref_name in gene_set:
                    ensp_to_gene[ensp] = pref_name
                    gene_to_ensp[pref_name] = ensp

    print(f"Mapped {len(gene_to_ensp)} target genes to STRING ENSP IDs.")
    target_ensps = set(gene_to_ensp.values())

    # 4.2 Stream links detailed to construct the network
    print(f"Streaming detailed interactions from {STRING_LINKS_FILE}...")
    edges = []
    links_count = 0
    with gzip.open(STRING_LINKS_FILE, 'rt', encoding='utf-8', errors='ignore') as f:
        header = f.readline().strip().split()
        p1_idx = header.index('protein1')
        p2_idx = header.index('protein2')
        score_idx = header.index('combined_score')

        for line in f:
            links_count += 1
            if links_count % 10000000 == 0:
                print(f"  Processed {links_count} interaction lines...")
            parts = line.strip().split()
            if len(parts) >= len(header):
                p1 = parts[p1_idx]
                p2 = parts[p2_idx]
                if p1 in target_ensps and p2 in target_ensps:
                    score = float(parts[score_idx])
                    if score >= 400: # Medium confidence or higher
                        g1 = ensp_to_gene[p1]
                        g2 = ensp_to_gene[p2]
                        edges.append((g1, g2, score / 1000.0)) # Normalize to 0-1 range

    print(f"Found {len(edges)} interactions within target genes.")

    # 4.3 Build Graph and compute network features
    G = nx.Graph()
    # Add all genes as nodes to ensure isolated nodes get included
    G.add_nodes_from(gene_list)
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    print("Computing local network topology measures...")
    degree_cent = nx.degree_centrality(G)
    between_cent = nx.betweenness_centrality(G, weight='weight')
    closeness_cent = nx.closeness_centrality(G)
    clustering_coeff = nx.clustering(G)

    topo_data = []
    for g in gene_list:
        topo_data.append({
            "Gene": g,
            "Degree_Centrality": degree_cent.get(g, 0.0),
            "Betweenness_Centrality": between_cent.get(g, 0.0),
            "Closeness_Centrality": closeness_cent.get(g, 0.0),
            "Clustering_Coefficient": clustering_coeff.get(g, 0.0)
        })

    print("Topological features computed successfully.")
    return pd.DataFrame(topo_data)

# 5. GPL Download and Caching
def get_gpl_mapping(gpl_id):
    cache_file = f"{gpl_id}_mapping.tsv"
    if os.path.exists(cache_file):
        print(f"Loading cached {gpl_id} mapping from {cache_file}...")
        df = pd.read_csv(cache_file, sep='\t')
        return dict(zip(df['ID'].astype(str), df['Symbol'].astype(str)))

    print(f"Downloading {gpl_id} platform annotation table from GEO...")
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?targ=self&view=data&form=text&acc={gpl_id}"
    r = requests.get(url, stream=True)
    if r.status_code != 200:
        print(f"ERROR downloading platform {gpl_id}: {r.status_code}")
        return {}

    mapping = {}
    header_found = False
    id_col = -1
    symbol_col = -1
    
    print("Parsing download stream...")
    for line in r.iter_lines():
        line_str = line.decode('utf-8', errors='ignore').strip()
        if not line_str or line_str.startswith('!') or line_str.startswith('#') or line_str.startswith('^'):
            continue
        
        parts = line_str.split('\t')
        if not header_found:
            parts_lower = [p.lower() for p in parts]
            if 'id' in parts_lower:
                header_found = True
                id_col = parts_lower.index('id')
                if 'gene symbol' in parts_lower:
                    symbol_col = parts_lower.index('gene symbol')
                elif 'symbol' in parts_lower:
                    symbol_col = parts_lower.index('symbol')
                else:
                    # Fallback to column index containing 'symbol'
                    for idx, col in enumerate(parts_lower):
                        if 'symbol' in col:
                            symbol_col = idx
                            break
                print(f"Header columns found: ID index={id_col}, Symbol index={symbol_col}")
            continue

        if id_col != -1 and symbol_col != -1 and len(parts) > max(id_col, symbol_col):
            probe_id = parts[id_col].strip().replace('"', '').replace("'", "")
            symbol = parts[symbol_col].strip().replace('"', '').replace("'", "")
            if symbol and symbol.lower() != 'nan':
                # Clean up if symbol has multiple names separated by space/slash
                cleaned_symbol = symbol.split('///')[0].strip().split('//')[0].strip().split()[0]
                mapping[probe_id] = cleaned_symbol

    # Cache mapping
    mapping_df = pd.DataFrame(list(mapping.items()), columns=['ID', 'Symbol'])
    mapping_df.to_csv(cache_file, sep='\t', index=False)
    print(f"Cached platform mapping with {len(mapping)} probes to {cache_file}.")
    return mapping

# 6. Process GSE expression datasets for Log Fold Change
def process_gse_expression(gene_list):
    print("\n--- STEP 5: Processing GSE Expression Datasets for Log Fold Changes (LFC) ---")
    gene_set = set(gene_list)
    expression_features = {gene: {"Expression_AD_LFC": 0.0, "Expression_PD_LFC": 0.0, "Expression_ALS_LFC": 0.0} for gene in gene_list}

    # Load and cache probe mappings
    gpl_cache = {}
    for disease, (gse_file, gpl_id) in GSE_FILES.items():
        if gpl_id not in gpl_cache:
            gpl_cache[gpl_id] = get_gpl_mapping(gpl_id)

    # Process each GSE matrix file
    for disease, (gse_file, gpl_id) in GSE_FILES.items():
        if not os.path.exists(gse_file):
            print(f"ERROR: {gse_file} not found. Skipping expression LFC for this disease.")
            continue

        print(f"Processing gene expression in {gse_file} ({disease})...")
        probe_map = gpl_cache[gpl_id]
        
        # 6.1 Parse sample group classes
        case_indices = []
        control_indices = []
        sample_ids = []
        is_table = False
        
        gene_expression_lfc = {}
        gene_probe_values = {} # Map gene symbol -> list of lists of values
        
        with gzip.open(gse_file, 'rt', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                
                # Check for metadata rows
                if line_str.startswith('!'):
                    # Save sample geo accessions to verify indices
                    if line_str.startswith('!Series_sample_id') or line_str.startswith('!Sample_geo_accession'):
                        sample_ids = line_str.split('\t')[1:]
                    
                    # Read sample disease classifications
                    if line_str.startswith('!Sample_characteristics_ch1') or line_str.startswith('!Sample_description'):
                        parts = line_str.split('\t')[1:]
                        for col_idx, val in enumerate(parts):
                            val_clean = val.lower().replace('"', '').strip()
                            # Classification for AD: GSE5281
                            if disease == "AD":
                                if "alzheimer" in val_clean:
                                    if col_idx not in case_indices: case_indices.append(col_idx)
                                elif "normal" in val_clean or "ad control" in val_clean:
                                    if col_idx not in control_indices: control_indices.append(col_idx)
                            # Classification for PD: GSE7621
                            elif disease == "PD":
                                if "parkinson" in val_clean:
                                    if col_idx not in case_indices: case_indices.append(col_idx)
                                elif "control" in val_clean or "normal" in val_clean:
                                    if col_idx not in control_indices: control_indices.append(col_idx)
                            # Classification for ALS: GSE112680
                            elif disease == "ALS":
                                if "diagnosis: als" in val_clean:
                                    if col_idx not in case_indices: case_indices.append(col_idx)
                                elif "diagnosis: con" in val_clean:
                                    if col_idx not in control_indices: control_indices.append(col_idx)
                    continue

                # Header of the expression table
                if line_str.startswith('"ID_REF"') or line_str.startswith('ID_REF') or line_str.startswith('"ID"') or line_str.startswith('ID'):
                    is_table = True
                    print(f"  Classified samples: {len(case_indices)} Cases, {len(control_indices)} Controls.")
                    continue

                if is_table:
                    if line_str.startswith('!'):
                        break # End of table
                    parts = line_str.split('\t')
                    probe_id = parts[0].replace('"', '').strip()
                    gene = probe_map.get(probe_id)
                    
                    if gene in gene_set:
                        # Convert column values to float
                        vals = []
                        for v in parts[1:]:
                            v_clean = v.replace('"', '').strip()
                            try:
                                vals.append(float(v_clean))
                            except ValueError:
                                vals.append(np.nan)
                                
                        if len(vals) > 0:
                            if gene not in gene_probe_values:
                                gene_probe_values[gene] = []
                            gene_probe_values[gene].append(vals)

        # 6.2 Compute LFC for each gene by aggregating its probes
        print(f"  Calculating Log Fold Change for target genes...")
        # Determine if we need to log2-transform (check max value of all parsed probes)
        all_vals_flat = [v for probe_vals in gene_probe_values.values() for pv in probe_vals for v in pv if not np.isnan(v)]
        need_log = False
        if all_vals_flat:
            max_val = max(all_vals_flat)
            if max_val > 50.0:
                need_log = True
                print(f"  Detected non-log-transformed expression data (max value = {max_val:.2f}). Applying log2 transformation.")
            else:
                print(f"  Detected log-transformed expression data (max value = {max_val:.2f}).")

        for gene, all_probe_vals in gene_probe_values.items():
            probe_lfcs = []
            for vals in all_probe_vals:
                if need_log:
                    # apply log2(x + 1.0)
                    vals_processed = [np.log2(v + 1.0) if (not np.isnan(v) and v >= 0) else np.nan for v in vals]
                else:
                    vals_processed = vals

                case_vals = [vals_processed[i] for i in case_indices if i < len(vals_processed) and not np.isnan(vals_processed[i])]
                control_vals = [vals_processed[i] for i in control_indices if i < len(vals_processed) and not np.isnan(vals_processed[i])]
                if len(case_vals) > 0 and len(control_vals) > 0:
                    lfc = np.mean(case_vals) - np.mean(control_vals)
                    probe_lfcs.append(lfc)
            if len(probe_lfcs) > 0:
                gene_expression_lfc[gene] = np.mean(probe_lfcs)

        # 6.3 Save calculated LFC features
        feature_col = f"Expression_{disease}_LFC"
        for gene, lfc_val in gene_expression_lfc.items():
            expression_features[gene][feature_col] = lfc_val

    # Convert to DataFrame
    df_data = []
    for g, lfcs in expression_features.items():
        df_data.append({
            "Gene": g,
            "Expression_AD_LFC": lfcs["Expression_AD_LFC"],
            "Expression_PD_LFC": lfcs["Expression_PD_LFC"],
            "Expression_ALS_LFC": lfcs["Expression_ALS_LFC"]
        })
        
    print("Gene expression features processed.")
    return pd.DataFrame(df_data)

# 7. Reactome Pathways Mapping
def process_reactome_pathways(gene_list, annotation_map):
    print("\n--- STEP 6: Processing Reactome Pathways ---")
    if not os.path.exists(REACTOME_FILE):
        print(f"ERROR: {REACTOME_FILE} not found. Skipping Reactome pathway counts.")
        return pd.DataFrame(columns=['Gene', 'Reactome_Pathway_Count'])

    # Build UniProt ID set of our genes
    uniprot_to_gene = {}
    for g in gene_list:
        annot = annotation_map.get(g, {})
        up_id = annot.get('uniprot_id')
        if up_id:
            uniprot_to_gene[up_id] = g
            
    uniprot_set = set(uniprot_to_gene.keys())
    gene_pathways = {gene: set() for gene in gene_list}

    print(f"Reading Reactome pathways from {REACTOME_FILE}...")
    with open(REACTOME_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 6:
                uniprot_id = parts[0]
                species = parts[5]
                if species == "Homo sapiens" and uniprot_id in uniprot_set:
                    pathway_id = parts[1]
                    gene = uniprot_to_gene[uniprot_id]
                    gene_pathways[gene].add(pathway_id)

    # Convert to counts DataFrame
    df_data = []
    for g in gene_list:
        df_data.append({
            "Gene": g,
            "Reactome_Pathway_Count": len(gene_pathways[g])
        })
        
    print("Reactome pathway features processed.")
    return pd.DataFrame(df_data)

# 8. Gene Ontology and go-basic.obo parsing
def process_gene_ontology(gene_list, annotation_map):
    print("\n--- STEP 7: Parsing Gene Ontology (go-basic.obo) ---")
    if not os.path.exists(GO_OBO_FILE):
        print(f"ERROR: {GO_OBO_FILE} not found. Skipping GO specificity features.")
        # fallback counts directly from API without OBO validation
        df_data = []
        for g in gene_list:
            annot = annotation_map.get(g, {})
            df_data.append({
                "Gene": g,
                "GO_BP_Count": len(annot.get('go_bp', [])),
                "GO_MF_Count": len(annot.get('go_mf', [])),
                "GO_CC_Count": len(annot.get('go_cc', [])),
                "Is_Brain_Cellular_Component": 0
            })
        return pd.DataFrame(df_data)

    print("Parsing go-basic.obo terms...")
    go_term_names = {}
    go_namespaces = {}
    
    current_term = {}
    with open(GO_OBO_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line_str = line.strip()
            if line_str == "[Term]":
                if 'id' in current_term and 'name' in current_term:
                    go_term_names[current_term['id']] = current_term['name']
                    go_namespaces[current_term['id']] = current_term.get('namespace', '')
                current_term = {}
            elif line_str.startswith('id: '):
                current_term['id'] = line_str[4:].strip()
            elif line_str.startswith('name: '):
                current_term['name'] = line_str[6:].strip()
            elif line_str.startswith('namespace: '):
                current_term['namespace'] = line_str[11:].strip()
                
        # save the last term
        if 'id' in current_term and 'name' in current_term:
            go_term_names[current_term['id']] = current_term['name']
            go_namespaces[current_term['id']] = current_term.get('namespace', '')

    print(f"Loaded {len(go_term_names)} ontology term definitions.")

    df_data = []
    brain_keywords = ["synap", "neuron", "myelin", "axon", "brain", "dendrit"]

    for g in gene_list:
        annot = annotation_map.get(g, {})
        bp_list = annot.get('go_bp', [])
        mf_list = annot.get('go_mf', [])
        cc_list = annot.get('go_cc', [])

        # Count validated GO terms (where namespace matches in the OBO, or fallback to API lists)
        go_bp_count = sum(1 for term in bp_list if go_namespaces.get(term) == 'biological_process' or term in go_namespaces)
        go_mf_count = sum(1 for term in mf_list if go_namespaces.get(term) == 'molecular_function' or term in go_namespaces)
        go_cc_count = sum(1 for term in cc_list if go_namespaces.get(term) == 'cellular_component' or term in go_namespaces)

        # Check if CC terms contain any brain keyword
        is_brain_cc = 0
        for term in cc_list:
            term_name = go_term_names.get(term, "").lower()
            if any(kw in term_name for kw in brain_keywords):
                is_brain_cc = 1
                break

        df_data.append({
            "Gene": g,
            "GO_BP_Count": go_bp_count,
            "GO_MF_Count": go_mf_count,
            "GO_CC_Count": go_cc_count,
            "Is_Brain_Cellular_Component": is_brain_cc
        })

    print("Gene Ontology features processed.")
    return pd.DataFrame(df_data)

# 9. Main Pipeline execution
def main():
    print("==================================================================")
    print("STARTING COMPREHENSIVE FEATURE ENGINEERING PIPELINE (ALL DATASETS)")
    print("==================================================================")

    # Step 1: DisGeNET Features & Focus Gene List
    bio_features, gene_list = process_biological_features()
    if bio_features is None or len(gene_list) == 0:
        print("ERROR during Step 1. Exiting.")
        return

    # Step 2: MyGene query
    annotation_map = query_mygene_info(gene_list)

    # Step 3: DISEASES database
    diseases_features = process_diseases_database(gene_list)

    # Step 4: Local STRING PPI topological centralities
    topo_features = process_local_string_ppi(gene_list)

    # Step 5 & 6: GSE Expression LFC
    expression_features = process_gse_expression(gene_list)

    # Step 7: Reactome pathway mapping
    reactome_features = process_reactome_pathways(gene_list, annotation_map)

    # Step 8: Gene Ontology features
    go_features = process_gene_ontology(gene_list, annotation_map)

    # Step 9: Merging everything
    print("\n--- STEP 8: Merging and Saving Final Dataset ---")
    final_df = bio_features
    final_df = pd.merge(final_df, diseases_features, on='Gene', how='left')
    final_df = pd.merge(final_df, topo_features, on='Gene', how='left')
    final_df = pd.merge(final_df, expression_features, on='Gene', how='left')
    final_df = pd.merge(final_df, reactome_features, on='Gene', how='left')
    final_df = pd.merge(final_df, go_features, on='Gene', how='left')

    # Fill NaN values with 0
    final_df.fillna(0.0, inplace=True)

    # Save to csv
    final_df.to_csv("final_features.csv", index=False)
    print(f"\nSUCCESS! Generated feature dataset saved to 'final_features.csv'")
    print(f"Dataset shape: {final_df.shape}")
    print("Columns included in final dataset:")
    for idx, col in enumerate(final_df.columns):
        print(f"  {idx + 1}. {col}")
        
    print("\nFeature Engineering Pipeline Completed!")
    print("==================================================================")

if __name__ == "__main__":
    main()
