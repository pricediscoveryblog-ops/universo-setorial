"""
universo.py — Price Discovery
Coleta TODAS as empresas com classificação setorial na B3 (exceto setor financeiro) e gera:
  - anual      : DFP; versão reapresentada (DFP seguinte) quando existir
  - trimestral : fluxos (DRE/DFC) por diferença dos acumulados (2T = 6M − 3M, 3T = 9M − 6M,
                 4T = anual − 9M); balanço = posição na data (não acumula)
  - ltm        : soma dos últimos 4 trimestres consecutivos (fluxos) + balanço do último trimestre

Saídas em saidas/universo/: base.csv.gz, cobertura.csv, auditoria.csv.gz, metadados.json,
diagnostico_dfc.csv.gz (linhas da DFC dos anos em que a busca textual não achou D&A, capex
ou pagamento de arrendamento — serve para calibrar os filtros);
conferencia_contas.csv.gz, conferencia_resumo.csv e comparativo_itr.csv.gz (preparação do CPC 51, ver cpc51.py)
"""
import gc
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

import coletor_setorial as cs
import cpc51

URL_DOC_DIR = {"DFP": f"{cs.BASE}/DOC/DFP/DADOS/", "ITR": f"{cs.BASE}/DOC/ITR/DADOS/"}
# preenchidos por ler_doc: data de divulgação (recebimento na CVM) e número de ações por documento
DISPONIB: dict[tuple, str] = {}   # (cnpj, DT_REFER) -> menor DT_RECEB
COMPOS: dict[tuple, tuple] = {}   # (cnpj, DT_REFER) -> (ações ON, ações PN) em circulação (sem tesouraria)
CAPITAL: dict[tuple, tuple] = {}  # (cnpj, DT_REFER ou ano do FRE) -> (ON emitidas, PN emitidas, ON tesouraria, PN tesouraria)
ENTREGAS: dict[tuple, tuple] = {}  # (cnpj, documento, DT_REFER) -> (primeira DT_RECEB, link do documento)
SAIDA = cs.SAIDAS / "universo"
# tesouraria do FRE acima desta fração do capital é tratada como erro de preenchimento (a regra da CVM limita a 10% das
# ações em circulação de cada classe): não é descontada e fica vazia na série
MAX_TESOURARIA_FRE = 0.15

FLUXOS = ["receita", "lucro_bruto", "ebit", "lucro_liquido", "lucro_controladores", "cpv", "da", "impairment", "ebitda",
          "pagamento_arrendamento", "pag_arrend_juros", "pag_arrend_principal", "ebitda_pre_ifrs16",
          "fco", "fco_reportado", "fco_juros_no_fco", "fco_div_no_fco", "capex_imobilizado", "capex_intangivel", "capex_imob_intang_combinado",
          "capex_ativo_contrato", "capex_organico", "vendas_imob_intang", "capex_organico_liquido",
          "aquisicoes_participacoes", "capex_total", "capex_total_liquido", "ativo_contrato_no_fco",
          "fcl_pos_arrend", "dividendos_pagos", "recompra_acoes", "dividendos_recompra", "resultado_financeiro", "receitas_financeiras",
          "despesas_financeiras", "ir_csll_pagos", "juros_pagos", "principal_pago", "servico_divida_pago",
          "servico_div_arrend_misto", "capex_frota_fco", "baixa_frota_valor_contabil", "capex_frota_liquido",
          # construção de concessões (ICPC 01) e valores reportados antes do ajuste
          "receita_construcao", "custo_construcao", "margem_construcao_dfc",
          # setor elétrico (eletricas.yaml): custo de implantação, VNR e variação dos saldos de concessão no período
          "custo_implantacao", "custo_implant_om", "vnr_atualizacao", "var_ativo_concessao", "var_ativo_fin_concessao",
          "var_bonificacao", "pis_cofins_diferidos", "equivalencia_patrimonial", "dividendos_recebidos", "var_ativo_concessao_dfc",
          *cs.REPORTADOS.values()]
# Segmentos B3 de concessões do modelo do intangível (sem ativo financeiro da concessão): a construção sai da
# receita, do CPV e dos lucros (cs.ajustar_construcao). Energia elétrica fica de fora (transmissão = ativo de
# contrato/financeiro; distribuição = bifurcação com ativo financeiro indenizável).
# Setor elétrico: tipo e ajustes por empresa (CNPJ) para o EBITDA ajustado (cs.ajustar_eletrico)
ELETRICAS = {cs.so_digitos(k): v for k, v in
             (yaml.safe_load(open("eletricas.yaml", encoding="utf-8")) or {}).items()} \
    if Path("eletricas.yaml").exists() else {}
SEG_CONSTRUCAO = {"exploracao de rodovias", "agua e saneamento", "servicos de apoio e armazenagem",
                  "transporte ferroviario", "transporte hidroviario"}
ESTOQUES = ["ativo_total", "ativo_circulante", "caixa", "passivo_circulante", "passivo_nao_circulante",
            "patrimonio_liquido", "emprestimos_financiamentos", "passivo_arrendamento",
            "divida_bruta_ex_arrend", "pl_controladores", "nao_controladores", "clientes", "estoques",
            "fornecedores", "ativo_concessao_saldo", "bonificacao_saldo", "goodwill", "investimentos_coligadas"]
# fluxos que não deveriam ser negativos num trimestre (sinal de quebra na diferença)
CHECAR_NEG = ["receita", "da", "capex_organico", "pagamento_arrendamento", "ir_csll_pagos", "juros_pagos",
              "principal_pago", "servico_divida_pago", "servico_div_arrend_misto"]


# --------------------------------------------------------------- utilidades
def anos_disponiveis(doc: str) -> list[int]:
    padrao = rf"{doc.lower()}_cia_aberta_(\d{{4}})\.zip"
    if not cs.OFFLINE:
        try:
            html = requests.get(URL_DOC_DIR[doc], timeout=60).text
            anos = sorted({int(a) for a in re.findall(padrao, html)})
            if anos:
                return anos
        except requests.RequestException as e:
            print(f"  ! não listei o diretório {doc} ({e}); usando cache")
    return sorted({int(m.group(1)) for p in cs.CACHE.glob(f"{doc.lower()}_cia_aberta_*.zip")
                   if (m := re.search(r"(\d{4})", p.name))})


def ler_doc(doc: str, ano: int, cnpjs: set[str], forcar: bool) -> pd.DataFrame:
    nome_zip = f"{doc.lower()}_cia_aberta_{ano}.zip"
    try:
        p = cs.baixar(URL_DOC_DIR[doc] + nome_zip, cs.CACHE / nome_zip, forcar=forcar)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"  ! {doc} {ano} indisponível: {e}")
        return pd.DataFrame()
    partes, com_con = [], set()
    with zipfile.ZipFile(p) as z:
        nomes = set(z.namelist())
        _ler_disponib_e_capital(z, nomes, doc, ano, cnpjs)
        # consolidado primeiro; individual só para quem não tem consolidado (economiza memória)
        for base in ("con", "ind"):
            alvo = cnpjs if base == "con" else cnpjs - com_con
            if not alvo:
                continue
            for demo in cs.DEMOS:
                nome = f"{doc.lower()}_cia_aberta_{demo}_{base}_{ano}.csv"
                if nome not in nomes:
                    continue
                df = pd.read_csv(z.open(nome), sep=";", encoding="latin-1", dtype=str,
                                 usecols=lambda c: c in cs.COLS)
                df = df[df["CNPJ_CIA"].map(cs.so_digitos).isin(alvo)]
                if df.empty:
                    continue
                if base == "con" and demo == "DRE":
                    com_con |= set(df["CNPJ_CIA"].map(cs.so_digitos))
                df["DEMO"], df["BASE"], df["ARQ_ANO"] = demo, base, ano
                partes.append(df)
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


def _ler_disponib_e_capital(z, nomes, doc, ano, cnpjs):
    """Data de recebimento de cada documento (arquivo-índice) e composição do capital."""
    idx = f"{doc.lower()}_cia_aberta_{ano}.csv"
    if idx in nomes:
        try:
            ix = pd.read_csv(z.open(idx), sep=";", encoding="latin-1", dtype=str,
                             usecols=lambda c: c in ("CNPJ_CIA", "DT_REFER", "DT_RECEB", "LINK_DOC"))
            ix["c"] = ix["CNPJ_CIA"].map(cs.so_digitos)
            ix = ix[ix["c"].isin(cnpjs)]
            # calendário de resultados: primeira entrega de cada documento (a versão original, não reapresentações)
            for _, lin in ix.sort_values("DT_RECEB").drop_duplicates(["c", "DT_REFER"]).iterrows():
                k = (lin["c"], doc.upper(), str(lin["DT_REFER"])[:10])
                dr = str(lin["DT_RECEB"])[:19]
                if k not in ENTREGAS or dr < ENTREGAS[k][0]:
                    ENTREGAS[k] = (dr, lin.get("LINK_DOC", "") or "")
            for (c, r), dr in ix.groupby(["c", "DT_REFER"])["DT_RECEB"].min().items():
                k = (c, str(r)[:10])
                DISPONIB[k] = min(DISPONIB.get(k, str(dr)[:10]), str(dr)[:10])
        except Exception as e:  # noqa: BLE001
            print(f"  ! índice {idx}: {e}")
    cp = [n for n in nomes if "composicao_capital" in n]
    if not cp:
        return
    try:
        c = pd.read_csv(z.open(cp[0]), sep=";", encoding="latin-1", dtype=str)
        def achar(*partes):
            return next((col for col in c.columns if all(p in col.upper() for p in partes)), None)
        on_i, pn_i = achar("ORDIN", "INTEGR"), achar("PREF", "INTEGR")
        on_t, pn_t = achar("ORDIN", "TESOUR"), achar("PREF", "TESOUR")
        if not on_i:
            print(f"  ! composição do capital sem colunas esperadas: {list(c.columns)[:12]}")
            return
        c["c"] = c["CNPJ_CIA"].map(cs.so_digitos)
        c = c[c["c"].isin(cnpjs)]
        if "VERSAO" in c.columns:
            c["VERSAO"] = pd.to_numeric(c["VERSAO"], errors="coerce").fillna(0)
            c = c.sort_values("VERSAO").drop_duplicates(["c", "DT_REFER"], keep="last")
        num = lambda col: pd.to_numeric(c[col], errors="coerce").fillna(0) if col else pd.Series(0.0, index=c.index)
        on = num(on_i) - num(on_t)
        pn = num(pn_i) - num(pn_t)
        for cc, r, a, b in zip(c["c"], c["DT_REFER"], on, pn):
            COMPOS[(cc, str(r)[:10])] = (float(a), float(b))
        # emitidas e em tesouraria, separadas (série histórica do app); sem a coluna de tesouraria no arquivo = vazio
        tes = lambda col: num(col) if col else pd.Series(0.0 if on_t else np.nan, index=c.index)
        for cc, r, *q in zip(c["c"], c["DT_REFER"], num(on_i), num(pn_i), tes(on_t), tes(pn_t)):
            CAPITAL[(cc, str(r)[:10])] = tuple(float(x) for x in q)
    except Exception as e:  # noqa: BLE001
        print(f"  ! composição do capital {cp[0]}: {e}")


def _tesouraria_fre(z, cnpjs: set[str]) -> dict:
    """Ações em tesouraria (ON, PN) da posição acionária do FRE (item 15.1, linha 'Ações Tesouraria' da própria
    companhia, sem acionista relacionado), última versão entregue no ano. Empresa sem a linha fica de fora."""
    arq = [n for n in z.namelist() if "posicao_acionaria" in n.lower() and "classe" not in n.lower()]
    if not arq:
        return {}
    p = pd.read_csv(z.open(arq[0]), sep=";", encoding="latin-1", dtype=str)
    col = lambda *ps, ex=(): next((x for x in p.columns if all(k in cs.norm(x) for k in ps)
                                   and not any(k in cs.norm(x) for k in ex)), None)
    c_cnpj, c_ver, c_pai = col("cnpj", "companhia"), col("versao"), col("id", "relacionado")
    c_on, c_pn = col("quantidade", "ordinaria"), col("quantidade", "preferencia")
    if not (c_cnpj and c_on and "Acionista" in p.columns):
        print(f"  ! FRE posição acionária: colunas inesperadas {list(p.columns)[:12]}")
        return {}
    p["c"] = p[c_cnpj].map(cs.so_digitos)
    p = p[p["c"].isin(cnpjs)].copy()
    if c_ver:
        p["_v"] = pd.to_numeric(p[c_ver], errors="coerce").fillna(0)
        p = p[p["_v"] == p.groupby("c")["_v"].transform("max")]
    p = p[p["Acionista"].fillna("").map(cs.norm).str.contains("tesouraria")]
    if c_pai:
        p = p[p[c_pai].fillna("").str.strip() == ""]
    num = lambda x: pd.to_numeric(p[x], errors="coerce").fillna(0) if x else pd.Series(0.0, index=p.index)
    p = p.assign(_on=num(c_on), _pn=num(c_pn)).drop_duplicates("c")
    return {c: (float(a), float(b)) for c, a, b in zip(p["c"], p["_on"], p["_pn"])}


def ler_fre_capital(anos: list[int], cnpjs: set[str]) -> dict:
    """Ações ON/PN do Formulário de Referência (item 17.1, capital social), por empresa e ano de referência.
    Usado nos anos sem composição do capital no ITR/DFP (os pacotes antigos não trazem essa seção).
    Preferência: capital integralizado > subscrito > emitido; última versão entregue no ano.
    Devolve (cnpj, ano) -> (ON, PN, descontada, PN emitida igual à ON): as ações em tesouraria da posição acionária do mesmo FRE já saem da
    quantidade, como no ITR/DFP; descontada=False quando o FRE não as informa ou o número não é plausível."""
    out = {}
    for ano in anos:
        nome_zip = f"fre_cia_aberta_{ano}.zip"
        try:
            p = cs.baixar(f"{cs.BASE}/DOC/FRE/DADOS/{nome_zip}", cs.CACHE / nome_zip, forcar=False)
        except Exception as e:  # noqa: BLE001
            print(f"  ! FRE {ano}: {e}")
            continue
        try:
            with zipfile.ZipFile(p) as z:
                arq = [n for n in z.namelist() if "capital_social" in n.lower()
                       and not re.search(r"classe|titulo|aumento|desdobramento|reducao", n.lower())]
                if not arq:
                    print(f"  ! FRE {ano}: arquivo de capital social não encontrado")
                    continue
                c = pd.read_csv(z.open(arq[0]), sep=";", encoding="latin-1", dtype=str)
                try:
                    tes = _tesouraria_fre(z, cnpjs)
                except Exception as e:  # noqa: BLE001 — sem tesouraria, o capital social segue valendo
                    print(f"  ! FRE {ano} tesouraria: {e}")
                    tes = {}
        except Exception as e:  # noqa: BLE001
            print(f"  ! FRE {ano}: {e}")
            continue
        col = lambda *ps: next((x for x in c.columns if all(p in cs.norm(x) for p in ps)), None)
        c_cnpj, c_ver, c_tipo = col("cnpj"), col("versao"), col("tipo", "capital")
        c_on, c_pn = col("quantidade", "ordinaria"), col("quantidade", "preferencia")
        if not (c_cnpj and c_on):
            print(f"  ! FRE {ano}: colunas inesperadas {list(c.columns)[:12]}")
            continue
        c["c"] = c[c_cnpj].map(cs.so_digitos)
        c = c[c["c"].isin(cnpjs)].copy()
        prio = {"integralizado": 0, "subscrito": 1, "emitido": 2}
        c["_p"] = c[c_tipo].map(lambda t: next((v for k, v in prio.items() if k in cs.norm(t)), 9)) if c_tipo else 0
        c["_v"] = pd.to_numeric(c[c_ver], errors="coerce").fillna(0) if c_ver else 0
        c = c[c["_p"] < 9] if c_tipo else c
        c = c.sort_values(["c", "_v", "_p"], ascending=[True, False, True]).drop_duplicates("c")
        num = lambda x: pd.to_numeric(c[x], errors="coerce").fillna(0) if x else pd.Series(0.0, index=c.index)
        for cc, on, pn in zip(c["c"], num(c_on), num(c_pn)):
            if on + pn > 0:
                t_on, t_pn = tes.get(cc, (np.nan, np.nan))
                if t_on > on or t_pn > pn or (t_on + t_pn) / (on + pn) > MAX_TESOURARIA_FRE:
                    print(f"  ! FRE {ano} {cc}: tesouraria de {(t_on + t_pn) / (on + pn):.0%} do capital, não considerada")
                    t_on = t_pn = np.nan
                ok = bool(np.isfinite(t_on + t_pn))
                out[(cc, ano)] = (float(on) - (t_on if ok else 0), float(pn) - (t_pn if ok else 0), ok,
                                  float(on) == float(pn))
                CAPITAL[(cc, ano)] = (float(on), float(pn), t_on, t_pn)
        print(f"  FRE {ano}: capital social de {len(c)} empresas; ações em tesouraria de {len(tes)}")
    return out


def _fim_exercicio(dt_ini: pd.Timestamp) -> pd.Timestamp:
    return dt_ini + pd.DateOffset(years=1) - pd.Timedelta(days=1)


def _trimestre(dt_ini: pd.Timestamp, dt_fim: pd.Timestamp) -> int:
    meses = (dt_fim.year - dt_ini.year) * 12 + dt_fim.month - dt_ini.month + 1
    return int(min(4, max(1, round(meses / 3))))


# ---------------------------------------------------------- snapshots (YTD)
def snapshots(df: pd.DataFrame, doc: str, aud: list, comparativo: bool = False,
              conf: "cpc51.Conferencia | None" = None) -> list[dict]:
    """Um registro por (empresa, documento, data): métricas acumuladas no exercício até a data.
    comparativo=True (só ITR): lê a coluna do ano anterior, com tipo "comparativo" — não entra na base, vai para
    comparativo_itr.csv.gz. conf: conferência código x descrição (só relatório)."""
    out = []
    if doc == "ITR":  # no ITR o 'penúltimo' é comparativo; a base usa só o período corrente
        df = df[df["ORDEM"] == ("penultimo" if comparativo else "ultimo")]
    for (cnpj, _dt_ref, ordem), g in df.groupby(["CNPJ_NUM", "DT_REFER", "ORDEM"], sort=False):
        base = "con" if ((g["BASE"] == "con") & (g["DEMO"] == "DRE")).any() else "ind"
        g = g[g["BASE"] == base]
        fluxo = g["DEMO"].isin(["DRE", "DFC_MI", "DFC_MD", "DVA"])
        if not fluxo.any() or g.loc[fluxo, "DT_INI"].isna().all():
            continue
        dt_ini = g.loc[fluxo, "DT_INI"].min()           # início do exercício (acumulado no ano)
        g = g[~fluxo | (g["DT_INI"] == dt_ini)]          # descarta a coluna "trimestre isolado" da DRE
        g = g.drop_duplicates(["DEMO", "CD_CONTA", "DT_INI", "DT_FIM"])
        dt_fim = g.loc[g["DEMO"].isin(["DRE", "DFC_MI", "DFC_MD"]), "DT_FIM"].max()
        if pd.isna(dt_fim):
            continue
        tipo = "comparativo" if comparativo else "reapresentado" if ordem == "penultimo" else "original"
        ctx = {"cnpj": cnpj, "doc": doc, "tipo": tipo, "dt_ini": dt_ini, "dt_fim": dt_fim,
               "arq_ano": int(g["ARQ_ANO"].iloc[0])}
        if conf is not None:
            conf.documento(g, ctx)
        a_tmp = []
        m = cs.calcular(g, a_tmp, ctx)
        exerc = _fim_exercicio(dt_ini)
        diag = []
        faltou = [k for k in ("da", "capex_organico") if pd.isna(m.get(k))]
        if pd.isna(m.get("pagamento_arrendamento")) and (m.get("passivo_arrendamento") or 0) > 0:
            faltou.append("pagamento_arrendamento")
        if "misturada com dívida" in (m.get("notas") or ""):
            faltou.append("arrendamento_misto")
        if doc == "DFP" and ordem == "ultimo" and faltou:
            dfc = g[g["DEMO"].isin(["DFC_MI", "DFC_MD"])]
            diag = [{"cnpj": cnpj, "exercicio": exerc.year, "faltou": ",".join(faltou), "demonstracao": r.DEMO,
                     "cd_conta": r.CD_CONTA, "ds_conta": r.DS_CONTA, "valor_rs_mm": r.VL}
                    for r in dfc.itertuples()]
        # setor elétrico: demonstrações completas das DFPs recentes, para calibrar as buscas do EBITDA ajustado
        diag_elet = []
        if cnpj in ELETRICAS and doc == "DFP" and ordem == "ultimo" and exerc.year >= datetime.now().year - 3:
            e_ = g[g["DEMO"].isin(["DRE", "BPA", "DFC_MI", "DFC_MD", "DVA"])]
            diag_elet = [{"cnpj": cnpj, "ticker": ELETRICAS[cnpj].get("ticker"), "tipo_eletrica": ELETRICAS[cnpj].get("tipo"),
                          "exercicio": exerc.year, "demonstracao": r.DEMO, "cd_conta": r.CD_CONTA,
                          "ds_conta": r.DS_CONTA, "valor_rs_mm": r.VL} for r in e_.itertuples()]
        out.append({"cnpj": cnpj, "doc": doc, "tipo": tipo, "dt_ini": dt_ini, "dt_fim": dt_fim,
                    "exercicio": exerc.year, "trimestre": 4 if doc == "DFP" else _trimestre(dt_ini, dt_fim),
                    "base": "consolidado" if base == "con" else "individual",
                    "denominacao": g["DENOM_CIA"].iloc[0], "arq_ano": ctx["arq_ano"], "m": m, "aud": a_tmp,
                    "norma": cpc51.norma_documento(dt_ini, comparativo=ordem == "penultimo"),
                    "diag": diag, "diag_elet": diag_elet})
    return out


# ------------------------------------------------------- montagem dos períodos
def _linha(s: dict, tipo: str, m: dict, periodo: str, fonte: str, notas: list, norma: str | None = None) -> dict:
    extra = [m.get("notas", "")] + notas
    return {"cnpj": s["cnpj"], "tipo": tipo, "exercicio": s["exercicio"], "trimestre": s["trimestre"],
            "periodo": periodo, "dt_ini": s["dt_ini"].date(), "dt_fim": s["dt_fim"].date(),
            "fonte": fonte, "base": s["base"], "regime_contabil": m.get("regime_contabil"),
            **{k: m.get(k) for k in FLUXOS + ESTOQUES + DERIVADAS},
            "margem_construcao": m.get("margem_construcao"), "fonte_construcao": m.get("fonte_construcao") or "",
            "fonte_ajuste_eletrico": m.get("fonte_ajuste_eletrico") or "",
            "notas": "; ".join(x for x in extra if x), "norma_dre": norma or s["norma"]}


DERIVADAS = ["div_liq_com_arrend", "div_liq_sem_arrend", "ncav", "margem_bruta", "margem_ebitda",
             "margem_ebitda_pre_ifrs16", "margem_liquida", "capex_org_receita", "capex_org_da",
             "div_liq_ebitda_ifrs16", "div_liq_ebitda_pre_ifrs16", "roe_pl_final",
             # cobertura da dívida (bases e índices; ver cs.derivadas)
             "desp_fin_liquida", "ebitda_menos_ir", "caixa_servico_divida", "caixa_servico_pos_capex",
             "ebitda_ir_capex", "servico_divida_c_arrend", "capex_cobertura", "cob_ebit_res_fin", "cob_juros_caixa", "dscr_ebitda",
             "dscr_pos_capex", "dscr_capex_arrend_den", "dscr_ebitda_arrend_den",
             # setor elétrico: EBITDA ajustado (≈ regulatório/caixa) e índices com ele
             "ebitda_ajustado", "margem_ebitda_ajustado", "div_liq_ebitda_ajustado", "caixa_servico_ajustado",
             "dscr_ebitda_ajustado"]


def gravar_por_ano(df: pd.DataFrame, prefixo: str) -> None:
    """Série diária particionada por ano em saidas/mercado/<prefixo>_<ano>.parquet. Anos fechados quase não mudam,
    então o Git só guarda de novo o arquivo do ano corrente (parquet sem carimbo de data: mesmo dado, mesmos bytes)."""
    pasta = Path("saidas/mercado")
    pasta.mkdir(parents=True, exist_ok=True)
    df = df.sort_values([c for c in ("cnpj", "ticker", "data") if c in df.columns])
    for ano, g in df.groupby(df["data"].dt.year):
        g.reset_index(drop=True).to_parquet(pasta / f"{prefixo}_{ano}.parquet", index=False, compression="zstd")


def _variacoes_saldos(snaps: list[dict], chaves=(("ativo_concessao_saldo", "var_ativo_concessao"),
                                                  ("ativo_fin_concessao_saldo", "var_ativo_fin_concessao"),
                                                  ("bonificacao_saldo", "var_bonificacao"))) -> None:
    """Variação acumulada no exercício de saldos do balanço (saldo na data − saldo no fim do exercício anterior),
    gravada em s["m"] como fluxo: o trimestre sai por diferença de acumulados e o LTM pela soma, como os demais.
    Saldo de referência = DFP do exercício anterior (reapresentado > original, como no anual)."""
    fye = {}
    for s in snaps:
        if s["doc"] != "DFP":
            continue
        a = fye.get(s["exercicio"])
        if a is None or (s["tipo"] == "reapresentado" and a["tipo"] == "original") or \
                (s["tipo"] == a["tipo"] and s["arq_ano"] > a["arq_ano"]):
            fye[s["exercicio"]] = s
    for s in snaps:
        ant = fye.get(s["exercicio"] - 1)
        for saldo, var in chaves:
            a, b = s["m"].get(saldo), ant["m"].get(saldo) if ant else np.nan
            # saldo ausente num dos lados fica NaN (não supõe zero: a busca textual pode ter falhado num ano)
            s["m"][var] = a - b if pd.notna(a) and pd.notna(b) else np.nan


def _dfc_confiavel(snaps: list[dict], tol: float = 0.10, n: int = 2) -> bool:
    """A DFC da empresa reproduz o Δ do ativo de contrato do balanço? Testa os n exercícios (DFP) mais recentes sem
    aquisição de participações: em todos, |Δ DFC − Δ BP| ≤ tol × |Δ BP|. Só então o Δ pela DFC substitui o do
    balanço nos períodos com compra de SPEs (ver cs.ajustar_eletrico). Anos antigos ficam de fora: o plano de contas
    e as linhas da DFC mudam com o tempo."""
    anos = {}
    for s in snaps:
        m = s["m"]
        if s["doc"] != "DFP" or s["tipo"] != "original":
            continue
        aq, vb, vd = m.get("aquisicoes_participacoes"), m.get("var_ativo_concessao"), m.get("var_ativo_concessao_dfc")
        if (aq is not None and pd.notna(aq) and aq > 0) or pd.isna(vb) or pd.isna(vd) or not vb:
            continue
        anos[s["exercicio"]] = abs(vd - vb) <= tol * abs(vb)
    rec = [anos[a] for a in sorted(anos, reverse=True)[:n]]
    return bool(rec) and all(rec)


# ------------------------------------------------- construção: trimestres pelo ano fechado (DFP) e LTM
# A diferença de acumulados só dá a construção do trimestre quando os dois acumulados (ITR/DFP) trazem a linha. Quando
# um deles não traz (a empresa divulga a construção na DFP e em só parte dos ITRs, ou troca DVA por DRE no ano), o
# trimestre fica sem construção e a receita, com ela dentro. Regra (só concessões de SEG_CONSTRUCAO):
#  1. Ano com DFP que identifica a construção e os 4 trimestres na base: construção dos trimestres sem valor =
#     construção do ano − trimestres identificados (um faltando: por diferença; mais de um: rateio pelo capex orgânico
#     desses trimestres). A margem de construção do ano segue a mesma conta. Limite: 90% da receita do trimestre.
#  2. LTM = soma da construção dos 4 trimestres, quando algum deles veio da regra 1.
# Mesma regra do coletor-concessoes (coletor/financeiro.py), que além disso estima pelo capex o que sobra.
RX_SEM_CONSTR = re.compile(r"^(não identificada|só margem)")
TETO_CONSTR = 0.9
COLS_LUCRO_CONSTR = ("lucro_bruto", "ebit", "ebitda", "ebitda_pre_ifrs16")
COLS_LL_CONSTR = ("lucro_liquido", "lucro_controladores")


def _sem_construcao(b: pd.DataFrame) -> pd.Series:
    return b["fonte_construcao"].fillna("").astype(str).str.match(RX_SEM_CONSTR) | \
        pd.to_numeric(b["receita_construcao"], errors="coerce").isna()


def _aplicar_construcao(b: pd.DataFrame, i, rc: float, cc: float, fonte: str) -> None:
    """Grava receita/custo de construção na linha i e refaz receita, CPV e lucros (descontando a margem já retirada)."""
    marg_ant = b.at[i, "margem_construcao"] if "margem_construcao" in b else 0.0
    marg_ant = 0.0 if pd.isna(marg_ant) else float(marg_ant)
    marg = rc - cc
    b.at[i, "receita_construcao"], b.at[i, "custo_construcao"] = rc, cc
    if pd.notna(b.at[i, "receita_reportada"]):
        b.at[i, "receita"] = b.at[i, "receita_reportada"] - rc
    cpv_rep = b.at[i, "cpv_reportado"] if "cpv_reportado" in b and pd.notna(b.at[i, "cpv_reportado"]) else b.at[i, "cpv"]
    if pd.notna(cpv_rep):
        b.at[i, "cpv"] = cpv_rep - cc
    d = marg - marg_ant
    if d:
        for k in COLS_LUCRO_CONSTR:
            if k in b and pd.notna(b.at[i, k]):
                b.at[i, k] = b.at[i, k] - d
        for k in COLS_LL_CONSTR:
            if k in b and pd.notna(b.at[i, k]):
                b.at[i, k] = b.at[i, k] - d * (1 - cs.IR_CS_CONSTRUCAO)
    b.at[i, "margem_construcao"] = marg
    b.at[i, "fonte_construcao"] = fonte


def _refazer_razoes(b: pd.DataFrame, idx) -> None:
    if not len(idx):
        return
    """Refaz as métricas derivadas (margens, alavancagem, coberturas) das linhas alteradas, com cs.derivadas."""
    for i in idx:
        try:
            m = cs.derivadas({k: (np.nan if v is None else v) for k, v in b.loc[i].to_dict().items()},
                             anual=b.at[i, "tipo"] != "trimestral")
        except Exception:  # noqa: BLE001 — linha sem algum campo: refaz só as margens
            rec = pd.to_numeric(b.at[i, "receita"], errors="coerce")
            for col, num in (("margem_bruta", "lucro_bruto"), ("margem_ebitda", "ebitda"), ("margem_liquida", "lucro_liquido")):
                if col in b and num in b:
                    b.at[i, col] = b.at[i, num] / rec if pd.notna(rec) and rec else np.nan
            continue
        for k in DERIVADAS:
            if k in b and k in m:
                b.at[i, k] = m[k]


def reconciliar_construcao(base: pd.DataFrame) -> pd.DataFrame:
    """Aplica as regras 1 e 2 acima às empresas de SEG_CONSTRUCAO. Marca receita_construcao_diferenca=True."""
    if base.empty or "receita_construcao" not in base or "segmento" not in base:
        return base
    b = base.copy()
    b["receita_construcao_diferenca"] = False
    concess = b["segmento"].map(lambda x: cs.norm(x) in SEG_CONSTRUCAO if pd.notna(x) else False)
    if not concess.any():
        return b
    sem = _sem_construcao(b)
    mexidos = []
    for _i, a in b[concess & (b["tipo"] == "anual") & ~sem].iterrows():
        q = b[(b["cnpj"] == a["cnpj"]) & (b["tipo"] == "trimestral") & (b["exercicio"] == a["exercicio"])]
        if len(q) != 4 or set(q["trimestre"]) != {1, 2, 3, 4}:
            continue
        falta = q.index[sem[q.index]]
        if not len(falta):
            continue
        ok = q.index.difference(falta)
        rc_q = pd.to_numeric(b.loc[ok, "receita_construcao"], errors="coerce")
        cc_q = pd.to_numeric(b.loc[ok, "custo_construcao"], errors="coerce").fillna(rc_q)
        resto = max(float(a["receita_construcao"]) - float(rc_q.sum()), 0.0)
        cc_a = pd.to_numeric(a.get("custo_construcao"), errors="coerce")
        m_a = float(a["receita_construcao"]) - float(cc_a) if pd.notna(cc_a) else 0.0
        m_resto = float(np.clip(m_a - float((rc_q - cc_q).sum()), 0.0, resto)) if resto > 0 else 0.0
        cap = pd.to_numeric(b.loc[falta, "capex_organico"], errors="coerce").clip(lower=0).fillna(0)
        rec = pd.to_numeric(b.loc[falta, "receita_reportada"], errors="coerce").clip(lower=0).fillna(0)
        w = cap if cap.sum() > 0 else (rec if rec.sum() > 0 else pd.Series(1.0, index=falta))
        w = w / w.sum()
        fonte = (f"por diferença: DFP {a['exercicio']} − trimestres identificados" if len(falta) == 1 else
                 f"rateio pelo capex: DFP {a['exercicio']} − trimestres identificados ({len(falta)} trimestres sem valor)")
        for i in falta:
            rc, mg = resto * w[i], m_resto * w[i]
            rr = b.at[i, "receita_reportada"]
            if pd.notna(rr) and rr > 0 and rc > TETO_CONSTR * rr:
                mg = mg * TETO_CONSTR * rr / rc if rc else 0.0
                rc = TETO_CONSTR * rr
            _aplicar_construcao(b, i, rc, rc - mg, fonte)
            b.at[i, "receita_construcao_diferenca"] = True
            mexidos.append(i)
    # LTM pela soma dos 4 trimestres (só onde algum trimestre veio por diferença)
    dt = pd.to_datetime(b["dt_fim"])
    for cnpj in b.loc[mexidos, "cnpj"].unique():
        q = b[(b["cnpj"] == cnpj) & (b["tipo"] == "trimestral")].assign(_dt=dt).sort_values("_dt").set_index("_dt")
        for i in b.index[(b["cnpj"] == cnpj) & (b["tipo"] == "ltm")]:
            d_ = dt[i]
            jan = q[q.index <= d_].tail(4)
            if len(jan) != 4 or jan.index.max() != d_ or jan.index.min() < d_ - pd.Timedelta(days=300):
                continue
            if not jan["receita_construcao_diferenca"].any():
                continue
            rc = pd.to_numeric(jan["receita_construcao"], errors="coerce")
            if rc.isna().any():
                continue
            cc = pd.to_numeric(jan["custo_construcao"], errors="coerce").fillna(rc)
            _aplicar_construcao(b, i, float(rc.sum()), float(cc.sum()), "soma dos 4 trimestres (parte por diferença do ano)")
            b.at[i, "receita_construcao_diferenca"] = True
            mexidos.append(i)
    _refazer_razoes(b, mexidos)
    print(f"  construção pelo ano fechado: {int((b['receita_construcao_diferenca'] & (b['tipo'] == 'trimestral')).sum())} "
          f"trimestres e {int((b['receita_construcao_diferenca'] & (b['tipo'] == 'ltm')).sum())} LTM", flush=True)
    return b


def montar_empresa(snaps: list[dict], n_anos: int, construcao: bool = False,
                   eletrica: dict | None = None) -> tuple[list, list, list]:
    """Retorna (linhas, auditoria, info) para uma empresa. construcao=True: concessão do modelo do intangível,
    a construção sai da receita, do CPV e dos lucros (ver cs.ajustar_construcao). eletrica: entrada de
    eletricas.yaml (tipo e ajustes do EBITDA ajustado, ver cs.ajustar_eletrico)."""
    def ajc(m):
        m = cs.ajustar_construcao(m, construcao)
        if construcao and not m.get("fonte_construcao"):
            m["fonte_construcao"] = "não identificada (DRE/DVA/DFC)"
        return cs.ajustar_eletrico(m, eletrica)
    if eletrica:
        _variacoes_saldos(snaps)
        eletrica = {**eletrica, "dfc_confiavel": _dfc_confiavel(snaps)}
    linhas, aud = [], []
    dfp = [s for s in snaps if s["doc"] == "DFP"]
    itr = [s for s in snaps if s["doc"] == "ITR"]

    # ---- anual: reapresentado (penúltimo da DFP seguinte) > original
    anual = {}
    for s in dfp:
        atual = anual.get(s["exercicio"])
        if atual is None or (s["tipo"] == "reapresentado" and atual["tipo"] == "original") or \
                (s["tipo"] == atual["tipo"] and s["arq_ano"] > atual["arq_ano"]):
            anual[s["exercicio"]] = s
    anos = sorted(anual)[-n_anos:]
    for ex in anos:
        s = anual[ex]
        m = cs.derivadas(ajc(dict(s["m"])), anual=True)
        linhas.append(_linha(s, "anual", m, str(ex), f"DFP {s['arq_ano']} ({s['tipo']})", []))
        aud += [{**a, "periodo": str(ex), "tipo_linha": "anual"} for a in s["aud"]]
    ano_min = anos[0] if anos else 9999

    # ---- trimestral: acumulados do ano (ITR 1-3 + DFP original como 4)
    ytd = {}
    for s in itr + [s for s in dfp if s["tipo"] == "original"]:
        if s["exercicio"] < ano_min:
            continue
        chave = (s["exercicio"], s["trimestre"])
        if chave not in ytd or s["arq_ano"] >= ytd[chave]["arq_ano"]:
            ytd[chave] = s
    trimestres = []
    for (ex, k) in sorted(ytd):
        s = ytd[(ex, k)]
        m, notas, norma = dict(s["m"]), [], s["norma"]
        if k > 1:
            ant = ytd.get((ex, k - 1))
            if ant is None:
                for f in FLUXOS:
                    m[f] = np.nan
                notas.append(f"acumulado do {k - 1}T ausente: fluxos do trimestre indisponíveis")
            else:
                norma = cpc51.norma_periodo([s["norma"], ant["norma"]])
                for f in FLUXOS:
                    a, b = m.get(f), ant["m"].get(f)
                    m[f] = a - b if pd.notna(a) and pd.notna(b) else np.nan
        neg = [f for f in CHECAR_NEG if pd.notna(m.get(f)) and m[f] < -1e-6]
        if neg:
            notas.append("trimestre implausível (negativo): " + ", ".join(neg) +
                         " — provável mudança de conta entre acumulados")
        m = cs.derivadas(ajc(m), anual=False)
        periodo = f"{k}T{str(ex)[2:]}"
        fonte = f"{s['doc']} {s['arq_ano']}" + ("" if k == 1 else " (dif. de acumulados)")
        row = _linha(s, "trimestral", m, periodo, fonte, notas, norma)
        linhas.append(row)
        trimestres.append((s, m, row))
        if s["doc"] == "ITR":
            aud += [{**a, "periodo": f"acum. {periodo}", "tipo_linha": "trimestral (acumulado)"} for a in s["aud"]]

    # ---- LTM: 4 trimestres consecutivos
    for i in range(3, len(trimestres)):
        janela = trimestres[i - 3:i + 1]
        datas = [t[0]["dt_fim"] for t in janela]
        if any(not (80 <= (datas[j + 1] - datas[j]).days <= 100) for j in range(3)):
            continue
        s, m_ult, _ = janela[-1]
        m = dict(m_ult)
        for f in FLUXOS:
            vals = [t[1].get(f) for t in janela]
            m[f] = float(np.sum(vals)) if all(pd.notna(v) for v in vals) else np.nan
        m = cs.derivadas(ajc(m), anual=True)
        problemas = [t[2]["periodo"] for t in janela if "implausível" in t[2]["notas"] or "ausente" in t[2]["notas"]]
        notas = [f"LTM inclui trimestres com alerta: {', '.join(problemas)}"] if problemas else []
        linhas.append(_linha(s, "ltm", m, f"LTM {s['trimestre']}T{str(s['exercicio'])[2:]}",
                             "soma 4 trimestres", notas, cpc51.norma_periodo(t[2]["norma_dre"] for t in janela)))

    info = {"anos_anuais": len(anos), "inicio_anual": anos[0] if anos else None,
            "fim_anual": anos[-1] if anos else None, "trimestres": len(trimestres),
            "ultimo_trimestre": trimestres[-1][2]["periodo"] if trimestres else None,
            "mes_fim_exercicio": sorted({s["dt_fim"].month for s in dfp}) if dfp else []}
    return linhas, aud, info


# --------------------------------------------------------------------- sucessões societárias
def ler_sucessoes(bruto: dict) -> tuple[dict, dict]:
    """(CNPJ atual -> anteriores, CNPJ atual -> regra {desde, ticker, acoes_novas_por_antiga}) de sucessoes.yaml."""
    suc, regras = {}, {}
    for k, v in bruto.items():
        k = cs.so_digitos(k)
        if isinstance(v, dict):
            regras[k] = {x: v[x] for x in ("desde", "ticker", "acoes_novas_por_antiga") if v.get(x)}
            v = v.get("anteriores")
        suc[k] = [cs.so_digitos(x) for x in (v or [])]
    return suc, regras


def separar_sucessoes(suc: dict, regras: dict, snaps: dict, *por_data: dict) -> None:
    """Deixa um só CNPJ por data-base em cada sucessão. Com `desde`: antes dessa data vale o anterior; dela em diante,
    o atual. Sem `desde`: vale o atual sempre que ele tem o documento. por_data: dicionários com chave (cnpj, data)."""
    def ref(s):                                  # data-base do documento (o comparativo é do ano seguinte)
        d = pd.Timestamp(s["dt_fim"])
        return d + pd.DateOffset(years=1) if s["tipo"] == "reapresentado" else d
    for atual, ants in suc.items():
        desde = regras.get(atual, {}).get("desde")
        if desde:
            corte = pd.Timestamp(str(desde))
            snaps[atual] = [s for s in snaps.get(atual, []) if ref(s) >= corte]
            for a in ants:
                snaps[a] = [s for s in snaps.get(a, []) if ref(s) < corte]
        for dic in por_data:
            for c, k in [x for x in dic if x[0] == atual or x[0] in ants]:
                d = pd.Timestamp(f"{k}-06-30") if isinstance(k, int) else pd.Timestamp(str(k))
                if desde:
                    fora = (d < corte) if c == atual else (d >= corte)
                else:
                    fora = c != atual and (atual, k) in dic
                if fora:
                    del dic[(c, k)]


# --------------------------------------------------------------------- rodar
def rodar(n_anos: int = 10, atualizar_b3: bool = False, limite: int = 0):
    cs.CACHE.mkdir(parents=True, exist_ok=True)
    b3 = cs.carregar_b3(atualizar_b3)
    cad = cs.carregar_cadastro()
    univ = b3[(b3["hasQuotation"] == "S") & (b3.get("na_lista_atual", "S") != "N") & (b3["cnpj"] != "")]
    univ = univ[univ["segmento"].map(cs.norm).str.len() > 0]
    univ = univ[univ["segmento"].map(cs.norm) != cs.B3_NAO_CLASSIF]
    univ = univ.drop_duplicates("cnpj")
    # fora só quem usa plano de contas de instituição financeira (bancos, seguradoras); o setor
    # "Financeiro" da B3 também tem shoppings, imóveis, holdings e B3/Cielo, que usam o plano geral
    financ = (univ["subsetor"].map(cs.norm).str.contains("intermediarios financeiros") |
              univ["segmento"].map(cs.norm).isin(["seguradoras", "resseguradoras"]))
    excluidas = univ[financ]
    univ = univ[~financ]
    if limite:
        univ = univ.head(limite)

    # CNPJ da B3 x CNPJ registrado na CVM: se não bate, tenta pela raiz (8 primeiros dígitos)
    cad_ok = cad.copy()
    cad_ok["_raiz"] = cad_ok["CNPJ_NUM"].str[:8]
    cad_ok["_ativo"] = cad_ok.get("SIT", pd.Series("", index=cad_ok.index)).map(cs.norm).str.contains("ativo")
    no_cad = set(cad_ok["CNPJ_NUM"])
    mapa, ajuste = {}, {}
    for c in pd.concat([univ["cnpj"], excluidas["cnpj"]]):
        if c in no_cad:
            mapa[c] = c
            continue
        cand = cad_ok[cad_ok["_raiz"] == c[:8]].sort_values("_ativo", ascending=False)
        if len(cand["CNPJ_NUM"].unique()) >= 1:
            mapa[c] = cand["CNPJ_NUM"].iloc[0]
            ajuste[c] = f"CNPJ da B3 ({c}) não está no cadastro CVM; usado {mapa[c]} (mesma raiz)"
        else:
            mapa[c] = c
    univ = univ.assign(cnpj_cvm=univ["cnpj"].map(mapa))
    excluidas = excluidas.assign(cnpj_cvm=excluidas["cnpj"].map(mapa))
    fin_cnpjs = set(excluidas["cnpj_cvm"])

    # sucessões societárias: CNPJ atual <- CNPJs anteriores (sucessoes.yaml)
    suc, regras_suc = {}, {}
    if Path("sucessoes.yaml").exists():
        suc, regras_suc = ler_sucessoes(yaml.safe_load(open("sucessoes.yaml", encoding="utf-8")) or {})
    anteriores = {a for lst in suc.values() for a in lst}
    cnpjs = set(univ["cnpj_cvm"]) | anteriores | fin_cnpjs
    estrutura_fin = []  # demonstrações completas de bancos e seguradoras (para mapear o plano de contas)
    print(f"Universo: {len(univ)} empresas ({len(excluidas)} bancos/seguradoras fora da v1)")

    snaps: dict[str, list] = {c: [] for c in cnpjs}
    comps: dict[str, list] = {c: [] for c in cnpjs}   # coluna comparativa dos ITRs (cpc51.py)
    conf = cpc51.Conferencia()
    for doc in ("DFP", "ITR"):
        anos = anos_disponiveis(doc)
        if not anos:
            print(f"  ! nenhum arquivo {doc} disponível")
            continue
        alvo = [a for a in anos if a >= max(anos) - n_anos]
        for ano in alvo:
            print(f"  {doc} {ano}...", flush=True)
            bruto = ler_doc(doc, ano, cnpjs, forcar=(ano >= max(anos) - 1 and not cs.OFFLINE))
            if bruto.empty:
                continue
            prep = cs.preparar(bruto)
            if fin_cnpjs:
                # bancos e seguradoras: DFP e ITR, período corrente. Nos fluxos fica o acumulado no exercício (a DRE
                # do ITR também traz o trimestre isolado, descartado como nas demais empresas); balanço na data
                f = prep[prep["CNPJ_NUM"].isin(fin_cnpjs) & (prep["ORDEM"] == "ultimo")]
                f = f[f["DEMO"] != "DVA"]
                for (cn, _ref), g in f.groupby(["CNPJ_NUM", "DT_REFER"]):
                    b = "con" if ((g["BASE"] == "con") & (g["DEMO"] == "DRE")).any() else "ind"
                    g = g[g["BASE"] == b]
                    fluxo = g["DEMO"].isin(["DRE", "DFC_MI", "DFC_MD"])
                    if not fluxo.any() or g.loc[fluxo, "DT_INI"].isna().all():
                        continue
                    dt_ini = g.loc[fluxo, "DT_INI"].min()
                    g = g[~fluxo | (g["DT_INI"] == dt_ini)].drop_duplicates(["DEMO", "CD_CONTA", "DT_FIM"])
                    fluxo = g["DEMO"].isin(["DRE", "DFC_MI", "DFC_MD"])
                    dt_fim = g.loc[fluxo, "DT_FIM"].max()
                    if pd.isna(dt_fim):
                        continue
                    g = g[fluxo | (g["DT_FIM"] == dt_fim)]
                    estrutura_fin.append(pd.DataFrame({
                        "cnpj": cn, "documento": doc, "exercicio": _fim_exercicio(dt_ini).year,
                        "trimestre": 4 if doc == "DFP" else _trimestre(dt_ini, dt_fim),
                        "dt_ini": dt_ini.date(), "dt_fim": dt_fim.date(), "arq_ano": ano,
                        "base": "consolidado" if b == "con" else "individual", "demonstracao": g["DEMO"],
                        "cd_conta": g["CD_CONTA"], "ds_conta": g["DS_CONTA"], "valor_rs_mm": g["VL"]}))
                prep = prep[~prep["CNPJ_NUM"].isin(fin_cnpjs - set(univ["cnpj_cvm"]))]
            for s in snapshots(prep, doc, [], conf=conf):
                snaps[s["cnpj"]].append(s)
            if doc == "ITR" and ano >= cpc51.comparativo_desde(anos):
                try:
                    for s in snapshots(prep, doc, [], comparativo=True):
                        comps[s["cnpj"]].append(s)
                except Exception as e:  # noqa: BLE001 — o comparativo não pode derrubar a base
                    print(f"  ! comparativo do ITR {ano}: {e}")
            del bruto
            gc.collect()

    separar_sucessoes(suc, regras_suc, snaps, DISPONIB, COMPOS, CAPITAL)
    linhas, aud, cob, diag, diag_elet, comparativo = [], [], [], [], [], []
    ident = univ.set_index("cnpj_cvm")
    for cnpj in sorted(set(univ["cnpj_cvm"])):
        r = ident.loc[cnpj]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        notas_emp = [ajuste[r["cnpj"]]] if r["cnpj"] in ajuste else []
        # emenda séries de CNPJs anteriores nos exercícios que o atual não cobre
        for ant in suc.get(cnpj, []) + suc.get(r["cnpj"], []):
            cobertos = {(s["doc"], s["exercicio"], s["trimestre"], s["tipo"]) for s in snaps.get(cnpj, [])}
            herd = [s for s in snaps.get(ant, []) if (s["doc"], s["exercicio"], s["trimestre"], s["tipo"]) not in cobertos]
            for s in herd:
                s = dict(s); s["cnpj"] = cnpj
                snaps.setdefault(cnpj, []).append(s)
            if herd:
                notas_emp.append(f"série emendada com CNPJ anterior {ant}")
        meta = {"empresa": r["tradingName"], "ticker": r["ticker_principal"], "setor": r["setor"],
                "subsetor": r["subsetor"], "segmento": r["segmento"]}
        if not snaps.get(cnpj):
            cob.append({"cnpj": cnpj, **meta, "anos_anuais": 0, "trimestres": 0,
                        "motivo": "nenhuma DFP/ITR estruturada encontrada", "observacao": "; ".join(notas_emp)})
            continue
        for s in snaps[cnpj]:
            diag += [{**d, "empresa": meta["empresa"], "ticker": meta["ticker"]} for d in s.get("diag", [])]
            diag_elet += s.get("diag_elet", [])
        l, a, info = montar_empresa(snaps[cnpj], n_anos, construcao=cs.norm(r["segmento"]) in SEG_CONSTRUCAO,
                                    eletrica=ELETRICAS.get(cnpj) or ELETRICAS.get(r["cnpj"]))
        linhas += [{**meta, **x} for x in l]
        try:
            comparativo += [{**meta, **x} for x in cpc51.montar_comparativo(
                comps.get(cnpj, []), snaps[cnpj], FLUXOS, cs.norm(r["segmento"]) in SEG_CONSTRUCAO)]
        except Exception as e:  # noqa: BLE001
            print(f"  ! comparativo de {meta['ticker']}: {e}")
        aud += [{"cnpj": cnpj, "empresa": meta["empresa"], **x} for x in a]
        cad_e = cad[cad["CNPJ_NUM"] == cnpj]
        motivo = "janela completa" if info["anos_anuais"] >= n_anos else "série mais curta"
        if info["anos_anuais"] < n_anos and "DT_REG" in cad_e and len(cad_e):
            dt_reg = pd.to_datetime(cad_e["DT_REG"], errors="coerce").min()
            if pd.notna(dt_reg) and info["inicio_anual"] and dt_reg.year >= info["inicio_anual"] - 1:
                motivo = f"registro na CVM em {dt_reg.date()}"
        obs = "" if info["mes_fim_exercicio"] in ([], [12]) else \
            f"exercício social termina no mês {info['mes_fim_exercicio']}"
        obs = "; ".join(x for x in [obs] + notas_emp if x)
        cob.append({"cnpj": cnpj, **meta, **{k: v for k, v in info.items() if k != "mes_fim_exercicio"},
                    "motivo": motivo, "observacao": obs})
    for _, r in excluidas.iterrows():
        cob.append({"cnpj": r["cnpj"], "empresa": r["tradingName"], "ticker": r["ticker_principal"],
                    "setor": r["setor"], "subsetor": r["subsetor"], "segmento": r["segmento"],
                    "anos_anuais": 0, "trimestres": 0,
                    "motivo": "banco/seguradora: plano de contas de instituição financeira (fora da v1)"})

    SAIDA.mkdir(parents=True, exist_ok=True)
    base = pd.DataFrame(linhas)
    base = reconciliar_construcao(base)   # trimestres sem a linha de construção pelo ano fechado (DFP); LTM pela soma
    base.to_csv(SAIDA / "base.csv.gz", index=False, compression="gzip")
    pd.DataFrame(cob).to_csv(SAIDA / "cobertura.csv", index=False)
    if aud:
        ad = pd.DataFrame(aud).drop(columns=["dt_ini", "dt_fim"], errors="ignore")
        ad.to_csv(SAIDA / "auditoria.csv.gz", index=False, compression="gzip")
    res_conf = {}
    try:
        res_conf = conf.gravar(SAIDA, {c: (r["tradingName"], r["ticker_principal"])
                                       for c, r in univ.drop_duplicates("cnpj_cvm").set_index("cnpj_cvm").iterrows()})
        if comparativo:
            pd.DataFrame(comparativo).to_csv(SAIDA / "comparativo_itr.csv.gz", index=False, compression="gzip")
            print(f"  -> comparativo_itr.csv.gz ({len(comparativo)} linhas)")
    except Exception as e:  # noqa: BLE001 — relatórios não podem derrubar a base
        print(f"  ! relatórios do CPC 51: {e}")
    fb = None
    if estrutura_fin:
        ef = pd.concat(estrutura_fin, ignore_index=True)
        ident_f = excluidas.drop_duplicates("cnpj_cvm").set_index("cnpj_cvm")
        for c, col in (("empresa", "tradingName"), ("ticker", "ticker_principal"), ("subsetor", "subsetor"),
                       ("segmento", "segmento")):
            ef[c] = ef["cnpj"].map(ident_f[col])
        ef.to_csv(SAIDA / "estrutura_financeiras.csv.gz", index=False, compression="gzip")
        print(f"  -> estrutura_financeiras.csv.gz ({len(ef)} linhas, {ef['cnpj'].nunique()} empresas)")
        import financeiras
        fb, fa = financeiras.calcular_financeiras(ef)
        # janela: os n_anos exercícios mais recentes com DFP; trimestral e LTM dentro da mesma janela
        ini_f = fb[fb["tipo"] == "anual"].groupby("cnpj")["exercicio"].apply(lambda s: sorted(set(s))[-n_anos:][0])
        fb = fb[fb["exercicio"] >= fb["cnpj"].map(ini_f).fillna(0)]
        fb.to_csv(SAIDA / "financeiras.csv.gz", index=False, compression="gzip")
        fa.to_csv(SAIDA / "auditoria_financeiras.csv.gz", index=False, compression="gzip")
        print(f"  -> financeiras.csv.gz ({len(fb)} linhas), auditoria_financeiras.csv.gz")
    if diag:
        pd.DataFrame(diag).to_csv(SAIDA / "diagnostico_dfc.csv.gz", index=False, compression="gzip")
    if diag_elet:
        pd.DataFrame(diag_elet).to_csv(SAIDA / "diagnostico_eletricas.csv.gz", index=False, compression="gzip")
        print(f"  -> diagnostico_eletricas.csv.gz ({len(diag_elet)} linhas)")
    # múltiplos de mercado (valor de mercado × PL, lucro e EBITDA), trimestrais e anuais
    try:
        import multiplos
        anos_compos = sorted({int(k[1][:4]) for k in COMPOS})
        ano_ini = int(base["exercicio"].min()) if len(base) else 0
        fre = ler_fre_capital(list(range(ano_ini, (anos_compos[0] if anos_compos else ano_ini) + 1)), cnpjs) \
            if ano_ini else {}
        multiplos.TROCAS.clear()
        multiplos.TROCAS.update({str(r["ticker"]).strip().upper(): float(r.get("acoes_novas_por_antiga", 1))
                                 for r in regras_suc.values() if r.get("ticker")})
        mult = multiplos.calcular(base, pd.concat([univ, excluidas], ignore_index=True), DISPONIB, COMPOS, suc,
                                  n_anos, fin=fb, fre=fre, capital=CAPITAL)
        if len(mult):
            mult.to_csv(SAIDA / "multiplos.csv.gz", index=False, compression="gzip")
            print(f"  -> multiplos.csv.gz ({len(mult)} linhas, {mult['cnpj'].nunique()} empresas)")
        if multiplos.SERIE_VM:
            vm = pd.concat(multiplos.SERIE_VM, ignore_index=True).dropna(subset=["valor_mercado"])
            gravar_por_ano(vm.astype({"valor_mercado": "float32", "ev_com_arrend": "float32",
                                      "ev_sem_arrend": "float32"}), "vm_ev")
            (SAIDA / "valor_mercado_diario.csv.gz").unlink(missing_ok=True)   # substituído por mercado/vm_ev_<ano>
            print(f"  -> mercado/vm_ev_<ano>.parquet ({len(vm)} linhas, {vm['cnpj'].nunique()} empresas, "
                  f"{vm['data'].min()} a {vm['data'].max()})")
        if multiplos.PRECOS:
            px_ = multiplos.PRECOS[0]
            px_ = px_[px_["data"] >= multiplos.INICIO_DIARIO][["data", "ticker", "raiz", "isin", "preco", "volume"]]
            gravar_por_ano(px_.astype({"preco": "float64", "volume": "float64"}), "precos")
            print(f"  -> mercado/precos_<ano>.parquet ({len(px_)} linhas, {px_['ticker'].nunique()} papéis)")
        if ENTREGAS:
            en = pd.DataFrame([(c, d, r, rb, lk) for (c, d, r), (rb, lk) in ENTREGAS.items()],
                              columns=["cnpj", "documento", "dt_refer", "dt_receb", "link"])
            en.to_csv(SAIDA / "entregas.csv.gz", index=False, compression="gzip")
            print(f"  -> entregas.csv.gz ({len(en)} documentos, {en['cnpj'].nunique()} empresas)")
        if multiplos.CAPITAL_SERIE:
            ca = pd.DataFrame(multiplos.CAPITAL_SERIE).sort_values(["cnpj", "data"]).reset_index(drop=True)
            Path("saidas/mercado").mkdir(parents=True, exist_ok=True)
            ca.to_parquet("saidas/mercado/acoes_capital.parquet", index=False, compression="zstd")
            print(f"  -> mercado/acoes_capital.parquet ({len(ca)} documentos, {ca['cnpj'].nunique()} empresas; "
                  f"{int(ca['tesouraria'].notna().sum())} com tesouraria; {int((ca['tesouraria'] > 0).sum())} com saldo; "
                  f"{int((ca['fator_eventos'] != 1).sum())} com fator de evento)")
        if multiplos.DIAG_ACOES:
            da = pd.DataFrame(multiplos.DIAG_ACOES)
            da.to_csv(SAIDA / "diagnostico_acoes.csv.gz", index=False, compression="gzip")
            print(f"  -> diagnostico_acoes.csv.gz ({len(da)} documentos; {int((da['escala'] == 1000).sum())} em milhares; "
                  f"{int(da['nota'].str.contains('salto|evento', na=False).sum())} saltos tratados)")
    except Exception as e:  # noqa: BLE001 — múltiplos não podem derrubar a base
        print(f"  ! múltiplos não calculados: {e}")
    meta = {"gerado_em": datetime.now().isoformat(timespec="minutes"), "empresas": len(univ),
            "empresas_com_dados": int((pd.DataFrame(cob)["anos_anuais"] > 0).sum()) if cob else 0,
            "linhas": len(base), "janela_anos": n_anos, "conferencia_contas": res_conf,
            "fontes": ["CVM Dados Abertos DFP/ITR", "B3 empresas listadas (classificação setorial)"]}
    (SAIDA / "metadados.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"  -> {SAIDA}/base.csv.gz ({len(base)} linhas), cobertura.csv, auditoria.csv.gz, "
          f"diagnostico_dfc.csv.gz ({len(diag)} linhas)")
