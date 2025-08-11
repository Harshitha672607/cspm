import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from dowhy import gcm
import io
import base64

async def process_yaml(yaml_data: dict):
    try:
        nodes = yaml_data['nodes']
        # return nodes
        edges = [tuple(edge) for edge in yaml_data['edges']]
        formulas = yaml_data['data']
        N = yaml_data.get('samples', 1000)

        # Step 1: Build Graph
        G = nx.DiGraph()
        G.add_edges_from(edges)
        pos = nx.spring_layout(G, seed=42)
        fig, ax = plt.subplots(figsize=(6, 4))
        nx.draw(G, pos, with_labels=True, node_size=2000, node_color="lightblue", arrowsize=20, ax=ax)
        plt.title("Causal DAG")

        # Convert plot to Base64
        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)

        # Step 2: Generate Data
        data = pd.DataFrame()
        np.random.seed(42)

        for var in nodes:
            expr = formulas.get(var)
            if expr.startswith("normal"):
                mean, std = eval(expr.strip("normal()"))
                data[var] = np.random.normal(mean, std, N)
            else:
                try:
                    data[var] = eval(expr, {"np": np}, data.to_dict(orient="series"))
                except Exception as e:
                    raise ValueError(f"Error in formula for {var}: {e}")

        # Step 3: Build Causal Model
        model = gcm.InvertibleStructuralCausalModel(G)
        gcm.auto.assign_causal_mechanisms(model, data)
        gcm.fit(model, data)
        return model, data, {
    "status": "Causal model built successfully",
    "graph_image_base64": image_base64,
    "data_sample": data.head(5).to_dict(orient="records")
}


    except Exception as e:
        raise RuntimeError(f"Failed to process YAML: {e}")
