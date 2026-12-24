"""
Price Discovery Scanning — ajuste da quantidade de ações por eventos societários (módulo sem Streamlit, compartilhado
entre o coletor, multiplos.py, e o app, mercado_aba.py).

A quantidade informada nos documentos muda com emissões, cancelamentos e recompras (o que interessa) e também com
desdobramentos, grupamentos e bonificações (só mudam a unidade de medida). fatores() devolve, para cada documento, o
multiplicador que leva a quantidade à base de ações de hoje.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

COLS_EV = ["data", "fator", "origem"]
INTEIROS = (2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 75, 100, 200, 250, 500, 1000)   # proporções usuais


def fator_acoes_b3(evento: str, fator_b3: float) -> float:
    """Novas ações por ação antiga a partir do fator publicado pela B3.
    A B3 publica desdobramento e bonificação em % de ações novas (100 = 1 nova para cada 1 antiga → 2,0) e grupamento
    como a quantidade resultante por ação antiga (0,1 = 10 para 1)."""
    if pd.isna(fator_b3) or fator_b3 <= 0:
        return np.nan
    e = unicodedata.normalize("NFKD", str(evento)).encode("ascii", "ignore").decode().upper().strip()
    if e.startswith("GRUPAMENTO"):
        return fator_b3 if fator_b3 < 1 else 1 / fator_b3
    if e.startswith("DESDOBRAMENTO") or e.startswith("BONIFICACAO"):
        return 1 + fator_b3 / 100
    return np.nan


def eventos_b3(prov: pd.DataFrame, raiz: str) -> pd.DataFrame:
    """Desdobramentos, grupamentos e bonificações da empresa (proventos.parquet, B3): data = dia seguinte à data-com,
    fator = ações novas por antiga. A B3 repete o evento por ISIN (recibos, classes): fica um por data, o da ON."""
    vazio = pd.DataFrame(columns=["data", "fator"])
    if prov is None or prov.empty:
        return vazio
    e = prov[(prov["raiz"] == raiz) & (prov["tipo"] == "acoes")].copy()
    e["fator"] = [fator_acoes_b3(a, b) for a, b in zip(e["evento"], e["fator_b3"])]
    e["data"] = pd.to_datetime(e["data_com"], errors="coerce") + pd.Timedelta(days=1)
    e = e.dropna(subset=["fator", "data"])
    if e.empty:
        return vazio
    e["_ord"] = (~e["isin"].fillna("").str[6:11].eq("ACNOR")).astype(int)
    melhor = e.groupby("data")["_ord"].transform("min")
    return e[e["_ord"] == melhor].drop_duplicates(["data", "evento", "fator"])[["data", "fator"]].sort_values("data")


def _proporcao(razao: float) -> tuple[float, float]:
    """(fator inteiro mais próximo, ou seu inverso; distância em log)."""
    alvo = razao if razao > 1 else 1 / razao
    n = min(INTEIROS, key=lambda k: abs(np.log(alvo / k)))
    return (float(n) if razao > 1 else 1 / n), abs(np.log(alvo / n))


def eventos_por_preco(preco: pd.Series) -> pd.DataFrame:
    """Candidatos a evento: preço que muda 1,8x ou mais num pregão, numa proporção usual (a lista da B3 tem lacunas).
    Só são aplicados quando a quantidade de ações dos documentos confirma (ver fatores)."""
    s = preco[preco > 0].dropna().sort_index()
    r = (s / s.shift(1)).dropna()
    out = []
    for d, x in r[np.abs(np.log(r)) >= np.log(1.8)].items():
        f, dist = _proporcao(1 / x)              # preço cai à metade => ações dobram
        if dist <= 0.15:
            out.append({"data": d, "fator": f})
    return pd.DataFrame(out, columns=["data", "fator"])


def eventos_por_documento(datas, totais, precos, mult) -> pd.DataFrame:
    """Eventos que nem a B3 nem o pregão mostram: quantidade que muda exatamente numa proporção usual entre dois
    documentos, com o preço indo na proporção inversa (ou ainda sem negociação, antes da abertura de capital)."""
    v, p = np.asarray(list(totais), float) * mult, np.asarray(list(precos), float)
    d, out = pd.DatetimeIndex(pd.to_datetime(list(datas))), []
    for i in range(1, len(v)):
        if not (v[i] > 0 and v[i - 1] > 0) or abs(np.log(v[i] / v[i - 1])) < np.log(1.8):
            continue
        f, dist = _proporcao(v[i] / v[i - 1])
        com_preco = p[i] > 0 and p[i - 1] > 0
        if (com_preco and dist < 0.005 and abs(np.log(v[i] / v[i - 1] * p[i] / p[i - 1])) < 0.45) or \
                (not p[i - 1] > 0 and dist < 0.0005):
            out.append({"data": d[i], "fator": f, "origem": "documentos"})
    return pd.DataFrame(out, columns=COLS_EV)


def ajustar_serie(datas, totais, precos, eventos: pd.DataFrame, **kw) -> np.ndarray:
    """fatores() com os eventos conhecidos e, depois, os que só aparecem nos documentos."""
    m = fatores(datas, totais, eventos, **kw)
    extra = eventos_por_documento(datas, totais, precos, m)
    for ev in extra.itertuples():
        m = np.where(pd.DatetimeIndex(pd.to_datetime(list(datas))) < ev.data, m * ev.fator, m)
    return m


def juntar_eventos(oficiais: pd.DataFrame, por_preco: pd.DataFrame | None = None) -> pd.DataFrame:
    """Eventos (data, fator = ações novas por antiga, origem). Eventos até 5 dias um do outro viram um só (grupamento
    seguido de desdobramento se anulam). Os detectados pelo preço só completam datas sem evento oficial a até 15 dias."""
    def limpar(e, origem):
        if e is None or not len(e):
            return pd.DataFrame(columns=COLS_EV)
        e = e[["data", "fator"]].copy()
        e["data"] = pd.to_datetime(e["data"])
        e["fator"] = pd.to_numeric(e["fator"], errors="coerce")
        return e[e["data"].notna() & (e["fator"] > 0)].drop_duplicates().assign(origem=origem)

    of, pr = limpar(oficiais, "oficial"), limpar(por_preco, "preço")
    if len(of) and len(pr):
        pr = pr[[not ((of["data"] - d).abs() <= pd.Timedelta(days=15)).any() for d in pr["data"]]]
    partes = [x for x in (of, pr) if len(x)]
    if not partes:
        return pd.DataFrame(columns=COLS_EV)
    e = pd.concat(partes, ignore_index=True).sort_values("data")
    grupo = (e["data"].diff() > pd.Timedelta(days=5)).cumsum()
    e = e.groupby(grupo).agg(data=("data", "last"), fator=("fator", "prod"), origem=("origem", "first"))
    return e[np.abs(np.log(e["fator"])) > 0.005].reset_index(drop=True)


def fatores(datas, totais, eventos: pd.DataFrame, dias_antes: int = 400, dias_depois: int = 200) -> np.ndarray:
    """Multiplicador de cada documento (datas em ordem crescente) para a base de ações mais recente.

    O documento pode mostrar o evento antes da data dele (ITR entregue depois do desdobramento) ou só no seguinte. Por
    isso, perto do evento, cada documento fica com a leitura (já ajustada ou não) mais próxima da quantidade do
    documento posterior (um FRE ou um balanço reapresentado pode já estar na base nova, e o ITR seguinte ainda não).
    Evento que nenhum documento mostra não é aplicado: criaria um salto que não existe."""
    d = pd.DatetimeIndex(pd.to_datetime(list(datas)))
    v = np.asarray(list(totais), dtype=float)
    mult = np.ones(len(v))
    if not len(v) or eventos is None or not len(eventos):
        return mult
    ok = np.flatnonzero(np.isfinite(v) & (v > 0))
    if not len(ok):
        return mult
    for ev in eventos.sort_values("data", ascending=False).itertuples():
        f, novo = float(ev.fator), mult.copy()
        if d[ok[-1]] < ev.data:                 # evento posterior ao último documento
            if ev.origem == "oficial":
                mult = mult * f
            continue
        ref, aplicado, fora = None, False, False
        for i in ok[::-1]:
            dias = (d[i] - ev.data).days
            atual = v[i] * mult[i]
            if dias > dias_depois or ref is None:
                usar = False
            elif aplicado and dias < -dias_antes:
                usar = True
            elif fora:                           # passou da janela e nenhum documento mostrou o evento
                break
            else:
                usar = abs(np.log(atual * f / ref)) < abs(np.log(atual / ref))
                if aplicado and not usar:        # depois de aplicado, só um valor quase igual ao seguinte fica de fora
                    usar = abs(np.log(atual / ref)) > 0.15
                folga = 0.15 if ev.origem == "preço" else 0.35
                if usar and not aplicado and abs(np.log(f)) > 0.5 and abs(np.log(atual * f / ref)) > folga:
                    usar = False                 # salto de outra natureza (emissão grande, erro de contagem)
                fora = dias < -dias_antes
            if usar:
                aplicado, novo[i] = True, mult[i] * f
            ref = v[i] * novo[i]
        if aplicado:
            pri = ok[0]
            novo[:pri] = novo[pri]
            mult = novo
    return mult
