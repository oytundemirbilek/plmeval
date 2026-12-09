"""Module to assign GO terms to a list of protein IDs using the UniProt SPARQL endpoint."""

import io
import time

import pandas as pd
from SPARQLWrapper import CSV, SPARQLWrapper


def assign_categories_with_go_terms(
    protein_ids: list[str], parent_go_term: str = "GO_0003674"
) -> pd.DataFrame:
    """Assign GO terms to a list of protein IDs using the UniProt SPARQL endpoint."""
    values = " ".join(f"uniprotkb:{pid}" for pid in protein_ids)
    sparql_query = f"""
        PREFIX obo:       <http://purl.obolibrary.org/obo/>
        PREFIX rdfs:      <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX owl:       <http://www.w3.org/2002/07/owl#>
        PREFIX up:        <http://purl.uniprot.org/core/>
        PREFIX uniprotkb: <http://purl.uniprot.org/uniprot/>

        SELECT DISTINCT ?accession ?go_id ?go_label
        WHERE {{
        VALUES ?protein {{ {values} }}
        ?protein up:classifiedWith ?protein_go_term .
        ?protein_go_term rdfs:subClassOf* ?go_term .
        FILTER (isIRI(?go_term) && ?go_term != obo:{parent_go_term})

        ?go_term rdfs:subClassOf obo:{parent_go_term} .
        ?go_term rdfs:label ?go_label .
        FILTER NOT EXISTS {{
            ?go_term rdfs:subClassOf ?intermediate_term .
            ?intermediate_term rdfs:subClassOf obo:{parent_go_term} .
            FILTER (?intermediate_term != ?go_term && ?intermediate_term != obo:{parent_go_term})
        }}
        BIND(REPLACE(STR(?go_term), "^.*/GO_", "GO:") AS ?go_id)
        BIND(STRAFTER(STR(?protein), "http://purl.uniprot.org/uniprot/") AS ?accession)
        }}
    """

    print(sparql_query)

    sparql = SPARQLWrapper("https://sparql.uniprot.org/sparql/")
    sparql.agent = "UniprotScript/1.0 (oytun.demirbilek@bogazici.edu.tr)"
    sparql.setReturnFormat(CSV)
    sparql.setTimeout(120)  # client-side timeout, in seconds

    sparql.setQuery(sparql_query)

    results = sparql.queryAndConvert()
    df = pd.read_csv(io.BytesIO(results))
    print(df)
    return df


GO_TERM = "GO_0003674"  # Molecular Function
# GO_TERM = "GO_0008150"  # Biological Process
# GO_TERM = "GO_0005575"  # Cellular Component
df_chunks = []
for chunk in pd.read_csv(
    "./datasets/deeploc_dataset_uniref50_checked.csv",
    index_col=0,
    chunksize=200,
):
    protein_ids = chunk["ACC"].tolist()
    category_chunk = assign_categories_with_go_terms(
        protein_ids=protein_ids, parent_go_term=GO_TERM
    )
    df_chunks.append(category_chunk)
    time.sleep(3)

categorydf = pd.concat(df_chunks, ignore_index=True)
categorydf.to_csv("./deeploc_goterms_molecular_function.csv", index=False)
