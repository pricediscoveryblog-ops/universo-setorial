"""
cpc51.py — Price Discovery
Preparação do coletor para o CPC 51 (IFRS 18), que vale para exercícios iniciados a partir de 01/01/2027
(Resolução CVM 237); primeiro documento: ITR do 1T27. Três peças, nenhuma altera os números de base.csv.gz:

1. Conferência código x descrição (só relatório): o coletor lê várias contas por código fixo (ex.: EBIT = DRE 3.05).
   Se a CVM mudar o sentido de um código, o número sairia errado sem aviso. Aqui cada código fixo é conferido contra a
   descrição esperada. Saídas: conferencia_contas.csv.gz (uma linha por divergência) e conferencia_resumo.csv
   (todas as descrições vistas em cada código, com contagem, para calibrar a regra). Nada é bloqueado.
2. Norma da DRE por período (coluna norma_dre): "CPC 26", "CPC 51" ou "misto" (LTM que soma trimestres das duas).
3. Comparativo reapresentado do ITR (comparativo_itr.csv.gz): a coluna do ano anterior dos ITRs, que a base descarta.
   Nos ITRs de 2027 é nela que vem 2026 na norma nova. Fica ao lado do valor original, para a ponte entre as normas.
"""
import re

import numpy as np
import pandas as pd

import coletor_setorial as cs

INICIO = pd.Timestamp("2027-01-01")
CPC26, CPC51, MISTO = "CPC 26", "CPC 51", "misto"
ANO_ITR = 2027   # a partir deste ano de ITR o comparativo é sempre guardado

# (demonstração, código) -> (descrição esperada, sem acento e minúscula; métrica que depende do código; obrigatória)
# obrigatória = a falta do código também é divergência
_DFC = ("DFC_MI", "DFC_MD")
CONTAS = {
    ("DRE", "3.01"): (r"receita", "receita", True),
    ("DRE", "3.02"): (r"custo", "cpv", False),
    ("DRE", "3.03"): (r"(?:resultado|lucro) bruto", "lucro_bruto", False),
    ("DRE", "3.05"): (r"antes do resultado financeiro", "ebit", True),
    ("DRE", "3.06"): (r"^resultado financeiro", "resultado_financeiro", True),
    ("DRE", "3.06.01"): (r"receitas? financeira", "receitas_financeiras", False),
    ("DRE", "3.06.02"): (r"despesas? financeira", "despesas_financeiras", False),
    ("DRE", "3.11"): (r"^(?!.*antes)(?:lucro|prejuizo|resultado).*(?:periodo|exercicio)", "lucro_liquido", True),
    ("BPA", "1"): (r"ativo total", "ativo_total", True),
    ("BPA", "1.01"): (r"^ativo circulante", "ativo_circulante", True),
    ("BPA", "1.01.01"): (r"caixa", "caixa", False),
    ("BPA", "1.01.02"): (r"aplicac", "caixa", False),
    ("BPA", "1.01.03"): (r"contas a receber|clientes", "clientes", False),
    ("BPA", "1.01.04"): (r"estoque", "estoques", False),
    ("BPA", "1.02.02"): (r"investimento", "investimentos_coligadas", False),
    ("BPA", "1.02.02.01"): (r"participac|coligad|controlad|investid|propriedade", "investimentos_coligadas", False),
    ("BPP", "2.01"): (r"^passivo circulante", "passivo_circulante", True),
    ("BPP", "2.01.02"): (r"fornecedor", "fornecedores", False),
    ("BPP", "2.01.04"): (r"emprestimo|financiamento", "emprestimos_financiamentos", False),
    ("BPP", "2.02"): (r"^passivo nao circulante", "passivo_nao_circulante", True),
    ("BPP", "2.02.01"): (r"emprestimo|financiamento", "emprestimos_financiamentos", False),
    ("BPP", "2.03"): (r"patrimonio liquido", "patrimonio_liquido", True),
    ("DFC", "6.01"): (r"operaciona", "fco", True),
    ("DFC", "6.02"): (r"investimento", "capex e aquisições", True),
    ("DFC", "6.03"): (r"financiamento", "serviço da dívida e dividendos", True),
    ("DVA", "7.01.01"): (r"venda", "receita_construcao (teste)", False),
    ("DVA", "7.02.02"): (r"materia|servico|energia", "custo_implant_om", False),
    ("DVA", "7.08.01"): (r"pessoal", "custo_implant_om", False),
}
CONTAS = {k: (re.compile(rx), uso, ob) for k, (rx, uso, ob) in CONTAS.items()}


# ------------------------------------------------------------------ 1. conferência código x descrição
class Conferencia:
    """Acumula a conferência de todos os documentos lidos. Só relata: não muda nem descarta valor."""

    def __init__(self):
        self.falhas, self.vistos, self.docs, self.docs_falha = [], {}, 0, 0

    def documento(self, g: pd.DataFrame, ctx: dict) -> None:
        """g = contas de um documento (já no período acumulado); ctx = identificação para o relatório."""
        self.docs += 1
        demo = g["DEMO"].where(~g["DEMO"].isin(_DFC), "DFC")
        presentes, antes = set(demo), len(self.falhas)
        achadas = set()
        alvo = g["CD_CONTA"].isin({c for _, c in CONTAS})
        for d, c, ds, n, v in zip(demo[alvo], g.loc[alvo, "CD_CONTA"], g.loc[alvo, "DS_CONTA"], g.loc[alvo, "DESC"],
                                  g.loc[alvo, "VL"]):
            regra = CONTAS.get((d, c))
            if regra is None:
                continue
            achadas.add((d, c))
            ok = bool(regra[0].search(n))
            k = (d, c, ds, ok)
            r = self.vistos.setdefault(k, {"documentos": 0, "com_valor": 0, "primeiro": ctx["dt_fim"], "ultimo": ctx["dt_fim"]})
            r["documentos"] += 1
            r["com_valor"] += int(pd.notna(v) and v != 0)
            r["primeiro"], r["ultimo"] = min(r["primeiro"], ctx["dt_fim"]), max(r["ultimo"], ctx["dt_fim"])
            if not ok:
                self._falha(ctx, d, c, ds, v, "descrição diferente da esperada", regra)
        for (d, c), regra in CONTAS.items():
            if regra[2] and d in presentes and (d, c) not in achadas:
                self._falha(ctx, d, c, "", np.nan, "conta ausente", regra)
        self.docs_falha += len(self.falhas) > antes

    def _falha(self, ctx, d, c, ds, v, problema, regra):
        self.falhas.append({**ctx, "demonstracao": d, "cd_conta": c, "ds_conta": ds, "valor_rs_mm": v,
                            "problema": problema, "esperado": regra[0].pattern, "metrica_afetada": regra[1]})

    def gravar(self, pasta, empresas: dict) -> dict:
        """empresas: cnpj -> (empresa, ticker). Devolve o resumo que vai para metadados.json."""
        cols = ["empresa", "ticker", "cnpj", "doc", "tipo", "arq_ano", "dt_ini", "dt_fim", "demonstracao", "cd_conta",
                "ds_conta", "valor_rs_mm", "problema", "esperado", "metrica_afetada"]
        f = pd.DataFrame(self.falhas)
        if len(f):
            f["empresa"] = f["cnpj"].map(lambda c: empresas.get(c, ("", ""))[0])
            f["ticker"] = f["cnpj"].map(lambda c: empresas.get(c, ("", ""))[1])
            for c in ("dt_ini", "dt_fim"):
                f[c] = pd.to_datetime(f[c]).dt.date
        f.reindex(columns=cols).to_csv(pasta / "conferencia_contas.csv.gz", index=False, compression="gzip")
        r = pd.DataFrame([{"demonstracao": d, "cd_conta": c, "ds_conta": ds, "confere": "sim" if ok else "NÃO", **v}
                          for (d, c, ds, ok), v in self.vistos.items()])
        if len(r):
            for c in ("primeiro", "ultimo"):
                r[c] = pd.to_datetime(r[c]).dt.date
            r = r.sort_values(["demonstracao", "cd_conta", "documentos"], ascending=[True, True, False])
        r.to_csv(pasta / "conferencia_resumo.csv", index=False)
        res = {"documentos": self.docs, "documentos_com_divergencia": self.docs_falha, "divergencias": len(self.falhas)}
        print(f"  -> conferencia_contas.csv.gz: {res['divergencias']} divergências em {res['documentos_com_divergencia']} "
              f"de {res['documentos']} documentos (só relatório)")
        return res


# ------------------------------------------------------------------ 2. norma da DRE
def norma_documento(dt_ini: pd.Timestamp, comparativo: bool = False) -> str:
    """Norma de uma coluna da demonstração. A coluna comparativa segue a norma do documento em que está, cujo
    exercício começa um ano depois (aplicação retrospectiva, CPC 51, C2)."""
    ini = pd.Timestamp(dt_ini) + (pd.DateOffset(years=1) if comparativo else pd.Timedelta(0))
    return CPC51 if ini >= INICIO else CPC26


def norma_periodo(normas) -> str:
    """Norma de um período somado ou subtraído de vários documentos."""
    n = set(normas)
    return n.pop() if len(n) == 1 else MISTO


# ------------------------------------------------------------------ 3. comparativo reapresentado do ITR
PONTE = ["receita", "lucro_bruto", "ebit", "equivalencia_patrimonial", "da", "ebitda", "resultado_financeiro",
         "lucro_liquido", "lucro_controladores", "fco_reportado"]


def comparativo_desde(anos_itr: list[int]) -> int:
    """Primeiro ano de ITR com o comparativo guardado: todos desde 2027 e, antes disso, só o mais recente (mantém a
    captura rodando com dados reais todo dia, em vez de estrear em maio de 2027)."""
    return min(max(anos_itr), ANO_ITR) if anos_itr else ANO_ITR


def montar_comparativo(comps: list[dict], snaps: list[dict], fluxos: list[str], construcao: bool) -> list[dict]:
    """Fluxos do ano anterior como reapresentados, no acumulado e no trimestre (diferença de acumulados reapresentados),
    ao lado do original. comps: colunas comparativas dos ITRs; do 4T em diante entra a DFP reapresentada pelo CPC 51.
    Saldos ficam fora: no ITR o balanço comparativo é o do fim do exercício anterior, não o do mesmo trimestre."""
    novo = [s for s in comps] + [s for s in snaps if s["doc"] == "DFP" and s["tipo"] == "reapresentado"
                                 and s["norma"] == CPC51]
    orig = [s for s in snaps if s["tipo"] == "original"]

    def por_trimestre(lst):
        d = {}
        for s in lst:
            k = (s["exercicio"], s["trimestre"])
            if k not in d or s["arq_ano"] >= d[k]["arq_ano"]:
                d[k] = s
        return d
    novo, orig = por_trimestre(novo), por_trimestre(orig)

    def fluxo(d, ex, k, isolado):
        """(valores, normas usadas) do acumulado ou do trimestre; None se faltar documento."""
        s, ant = d.get((ex, k)), d.get((ex, k - 1))
        if s is None or (isolado and k > 1 and ant is None):
            return None, []
        m = {f: s["m"].get(f) for f in fluxos}
        if isolado and k > 1:
            for f in fluxos:
                a, b = m[f], ant["m"].get(f)
                m[f] = a - b if pd.notna(a) and pd.notna(b) else np.nan
            return cs.ajustar_construcao(m, construcao), [s["norma"], ant["norma"]]
        return cs.ajustar_construcao(m, construcao), [s["norma"]]

    linhas = []
    for (ex, k), s in sorted(novo.items()):
        for isolado in (False, True):
            m, n = fluxo(novo, ex, k, isolado)
            if m is None:
                continue
            o, no = fluxo(orig, ex, k, isolado)
            linhas.append({"cnpj": s["cnpj"], "tipo": "trimestral" if isolado else "acumulado", "exercicio": ex,
                           "trimestre": k, "periodo": f"{k}T{str(ex)[2:]}" if isolado else f"acum. {k}T{str(ex)[2:]}",
                           "dt_ini": s["dt_ini"].date(), "dt_fim": s["dt_fim"].date(),
                           "fonte": f"{s['doc']} {s['arq_ano']} (comparativo)", "base": s["base"],
                           "norma_dre": norma_periodo(n), "norma_original": norma_periodo(no) if o else "",
                           **{f: m.get(f) for f in fluxos},
                           **{f"{f}_original": (o or {}).get(f, np.nan) for f in PONTE}})
    return linhas
