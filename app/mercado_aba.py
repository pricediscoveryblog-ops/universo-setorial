"""
Price Discovery Scanning — seções de mercado do app (módulo carregado por app.py):

- cotação diária com ajuste opcional por proventos (dividendos, JCP, rendimentos) e por eventos (desdobramentos,
  grupamentos, bonificações), e opção de valores reais (IPCA no Brasil, CPI nos EUA), mais valor de mercado e EV diários;
- mapa de calor das altas e baixas por setor (área = valor de mercado, cor = variação);
- estrutura societária (Formulário de Referência da CVM) com esquema de controle e gráfico de participações;
- modelo de negócio e breve histórico (curadoria em app/curadoria/<RAIZ>.yaml).

Fontes: cotações brutas da série histórica da B3 (COTAHIST), proventos da página de empresas listadas da B3, FRE da
CVM (Dados Abertos); EUA: Yahoo Finance (yfinance). Ajustes, índices reais e agregados são cálculo próprio.
"""
from __future__ import annotations

import os
import textwrap
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import capital

capital = importlib.reload(capital)      # o Streamlit Cloud mantém módulos importados entre deploys
fator_acoes_b3 = capital.fator_acoes_b3

RAIZ_APP = Path(__file__).resolve().parent
MERC = Path(os.environ.get("MERCADO_DIR", RAIZ_APP.parent / "saidas" / "mercado"))
MACRO = RAIZ_APP.parent / "saidas"
CURADORIA = RAIZ_APP / "curadoria"

EV_ACOES_APLICADOS = ("DESDOBRAMENTO", "GRUPAMENTO", "BONIFICACAO")



def _n(s) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper().strip()


def _versao(*padroes) -> tuple:
    return tuple(sorted((p.name, p.stat().st_mtime) for pad in padroes for p in MERC.glob(pad)))


# ================================================================== leitura (Brasil)
@st.cache_data(max_entries=40, show_spinner=False)
def precos_br(raiz: str, versao: tuple = ()) -> pd.DataFrame:
    arqs = sorted(MERC.glob("precos_*.parquet"))
    if not arqs:
        return pd.DataFrame()
    partes = [pd.read_parquet(a, filters=[("raiz", "==", raiz)]) for a in arqs]
    p = pd.concat([x for x in partes if len(x)], ignore_index=True) if any(len(x) for x in partes) else pd.DataFrame()
    if len(p):
        p["data"] = pd.to_datetime(p["data"])
        p = p.sort_values(["ticker", "data"]).drop_duplicates(["ticker", "data"], keep="last")
    return p


@st.cache_data(max_entries=40, show_spinner=False)
def vm_ev_br(cnpj: str, versao: tuple = ()) -> pd.DataFrame:
    arqs = sorted(MERC.glob("vm_ev_*.parquet"))
    if not arqs:
        return pd.DataFrame()
    partes = [pd.read_parquet(a, filters=[("cnpj", "==", cnpj)]) for a in arqs]
    v = pd.concat(partes, ignore_index=True)
    v["data"] = pd.to_datetime(v["data"])
    return v.sort_values("data")


@st.cache_data(max_entries=1, show_spinner=False)
def vm_ev_todos(versao: tuple = ()) -> pd.DataFrame:
    """Série diária de valor de mercado e EV de todas as empresas (base das altas e baixas)."""
    arqs = sorted(MERC.glob("vm_ev_*.parquet"))
    if not arqs:
        return pd.DataFrame()
    v = pd.concat([pd.read_parquet(a, columns=["data", "cnpj", "valor_mercado"]) for a in arqs], ignore_index=True)
    v["data"] = pd.to_datetime(v["data"])
    v["cnpj"] = v["cnpj"].astype(str).str.zfill(14)
    return v


@st.cache_data(max_entries=8, show_spinner=False)
def liquidez_br(d_fim, n_pregoes: int = 21, versao: tuple = ()) -> pd.DataFrame:
    """cnpj, liq: volume financeiro médio diário (R$ milhões) nos n pregões até d_fim, somando todas as classes de
    ações da empresa (COTAHIST da B3; cálculo próprio)."""
    d_fim = pd.Timestamp(d_fim)
    arqs = [MERC / f"precos_{a}.parquet" for a in (d_fim.year - 1, d_fim.year)]
    filtro = [("data", ">=", d_fim - pd.Timedelta(days=60)), ("data", "<=", d_fim)]
    partes = []
    for a in arqs:
        if a.exists():
            try:
                partes.append(pd.read_parquet(a, columns=["data", "raiz", "volume"], filters=filtro))
            except Exception:  # noqa: BLE001 — coluna data gravada como texto em arquivos antigos
                x = pd.read_parquet(a, columns=["data", "raiz", "volume"])
                x["data"] = pd.to_datetime(x["data"])
                partes.append(x[(x["data"] >= filtro[0][2]) & (x["data"] <= d_fim)])
    if not partes:
        return pd.DataFrame(columns=["cnpj", "liq"])
    p = pd.concat(partes, ignore_index=True)
    p["data"] = pd.to_datetime(p["data"])
    dias = sorted(p["data"].unique())[-n_pregoes:]
    p = p[p["data"].isin(dias)]
    por_dia = p.groupby(["raiz", "data"])["volume"].sum().reset_index()      # todas as classes no mesmo dia
    liq = (por_dia.groupby("raiz")["volume"].sum() / len(dias) / 1e6).rename("liq").reset_index()
    a_vm = MERC / f"vm_ev_{d_fim.year}.parquet"
    if not a_vm.exists():
        return pd.DataFrame(columns=["cnpj", "liq"])
    mapa = pd.read_parquet(a_vm, columns=["cnpj", "raiz"]).drop_duplicates()
    mapa["cnpj"] = mapa["cnpj"].astype(str).str.zfill(14)
    return mapa.merge(liq, on="raiz").groupby("cnpj", as_index=False)["liq"].sum()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def ibovespa(versao: tuple = ()) -> pd.DataFrame:
    """Ibovespa diário (data, indice, fech): arquivo do coletor (mercado.py); sem ele, direto do Yahoo Finance."""
    a = MERC / "indices.parquet"
    i = pd.read_parquet(a) if a.exists() else pd.DataFrame()
    if i.empty:
        try:
            import yfinance as yf
            h = yf.Ticker("^BVSP").history(period="2y", auto_adjust=False)
            i = pd.DataFrame({"data": pd.to_datetime(h.index).tz_localize(None).normalize(), "indice": "Ibovespa",
                              "fech": h["Close"].to_numpy(float)})
        except Exception:  # noqa: BLE001
            return pd.DataFrame(columns=["data", "indice", "fech"])
    i["data"] = pd.to_datetime(i["data"])
    i = i[i["indice"] == "Ibovespa"]      # o arquivo também traz SMLL, CDI e IMA-B (comparação no gráfico de cotação)
    return i[["data", "indice", "fech"]]


# ================================================================== séries de referência (comparação de desempenho)
@st.cache_data(ttl=6 * 3600, show_spinner="Carregando índices de referência…")
def referencias_br(versao: tuple = ()) -> pd.DataFrame:
    """Ibovespa, SMLL, CDI e IMA-B do arquivo do coletor (mercado.py). O que faltar no arquivo vem direto da fonte
    (plano B até a próxima execução do coletor; IMA-B depois de mai/2023 pela variação do ETF IMAB11)."""
    import referencias as ref
    a = MERC / "indices.parquet"
    i = pd.read_parquet(a) if a.exists() else pd.DataFrame(columns=ref.COLS)
    if "fonte" not in i:
        i["fonte"] = np.where(i["ticker"] == "^BVSP", "Yahoo Finance (^BVSP)", "")
    i["data"] = pd.to_datetime(i["data"])
    plano_b = {"^BVSP": lambda: ref._df(ref.yahoo("^BVSP"), "^BVSP", "Ibovespa", "Yahoo Finance (^BVSP)"),
               "SMLL": lambda: ref.smll(range(2015, pd.Timestamp.today().year + 1)),
               "CDI": ref.cdi, "IMA-B": ref.ima_b_rapido}
    partes = [i]
    for nome, tk in ref.BR.items():
        if (i["ticker"] == tk).any():
            continue
        try:
            partes.append(plano_b[tk]())
        except Exception:  # noqa: BLE001 — sem a série, ela só não aparece na lista
            pass
    out = pd.concat([x for x in partes if len(x)], ignore_index=True)
    inv = {v: k for k, v in ref.BR.items()}
    out["indice"] = out["ticker"].map(inv).fillna(out["indice"])
    out["data"] = pd.to_datetime(out["data"])
    return out.dropna(subset=["fech"]).sort_values(["indice", "data"])


@st.cache_data(ttl=12 * 3600, show_spinner="Baixando índices de referência do Yahoo Finance…")
def referencias_eua() -> pd.DataFrame:
    # cache de 12 h: mudar este corpo (ex.: lista de índices, hoje com Dow Jones) força o Streamlit a rebaixar as séries
    import referencias as ref
    partes = []
    for nome in ref.EUA:
        try:
            partes.append(ref.eua(nome))
        except Exception:  # noqa: BLE001
            pass
    if not partes:
        return pd.DataFrame(columns=ref.COLS)
    out = pd.concat(partes, ignore_index=True)
    out["data"] = pd.to_datetime(out["data"])
    return out


def retorno_indices(ind: pd.DataFrame, d_ini, d_fim, tol_ini: int = 3) -> dict:
    """{índice: (variação, data inicial, data final)} entre o último fechamento até d_ini (com até tol_ini dias de
    atraso) e o último até d_fim (até 3 dias). Mesma regra de datas das empresas nas altas e baixas."""
    out = {}
    if ind is None or ind.empty:
        return out
    d_ini, d_fim = pd.Timestamp(d_ini), pd.Timestamp(d_fim)
    for nome, g in ind.dropna(subset=["fech"]).sort_values("data").groupby("indice", sort=False):
        f = g[g["data"] <= d_fim].tail(1)
        i = g[g["data"] <= d_ini].tail(1)
        if f.empty or i.empty or (d_fim - f["data"].iloc[0]).days > 3 or (d_ini - i["data"].iloc[0]).days > tol_ini:
            continue
        out[nome] = (float(f["fech"].iloc[0] / i["fech"].iloc[0] - 1), i["data"].iloc[0], f["data"].iloc[0])
    return out


@st.cache_data(max_entries=1, show_spinner=False)
def proventos_br(versao: tuple = ()) -> pd.DataFrame:
    a = MERC / "proventos.parquet"
    if not a.exists():
        return pd.DataFrame()
    p = pd.read_parquet(a)
    for c in ("data_com", "data_aprovacao", "data_pagamento"):
        p[c] = pd.to_datetime(p[c], errors="coerce")
    return p


@st.cache_data(max_entries=1, show_spinner=False)
def acionistas_br(versao: tuple = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.read_parquet(MERC / "acionistas.parquet") if (MERC / "acionistas.parquet").exists() else pd.DataFrame()
    d = pd.read_parquet(MERC / "distribuicao_capital.parquet") if (MERC / "distribuicao_capital.parquet").exists() \
        else pd.DataFrame()
    return a, d


@st.cache_data(max_entries=2, show_spinner=False)
def indice_precos(eua: bool) -> pd.Series:
    """Índice de preços mensal (IPCA no Brasil, CPI-U nos EUA), indexado pelo mês (Period M)."""
    try:
        if eua:
            c = pd.read_csv(MACRO / "eua_macro" / "cpi_mensal.csv")
            s = pd.Series(c["cpi_indice"].to_numpy(float), index=pd.PeriodIndex(c["mes"], freq="M"))
        else:
            c = pd.read_csv(MACRO / "macro" / "ipca_mensal.csv")
            s = pd.Series((1 + c["ipca_mensal"].to_numpy(float) / 100).cumprod(), index=pd.PeriodIndex(c["mes"], freq="M"))
        return s.sort_index()
    except Exception:  # noqa: BLE001
        return pd.Series(dtype=float)


# ================================================================== leitura (EUA, Yahoo Finance)
@st.cache_data(ttl=12 * 3600, max_entries=30, show_spinner="Baixando cotações do Yahoo Finance…")
def precos_eua(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(preços brutos, eventos) de um ticker americano. O Yahoo devolve o fechamento já ajustado por desdobramentos;
    aqui ele volta ao preço negociado na data (fechamento × desdobramentos posteriores)."""
    import yfinance as yf
    h = yf.Ticker(ticker).history(start="2015-01-01", auto_adjust=False, actions=True)
    if h is None or h.empty:
        return pd.DataFrame(), pd.DataFrame()
    h = h.reset_index()
    h["data"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
    sp = h["Stock Splits"].replace(0, 1).fillna(1).to_numpy(float)
    posteriores = np.cumprod(sp[::-1])[::-1] / sp            # produto dos desdobramentos depois de cada data
    p = pd.DataFrame({"data": h["data"], "ticker": ticker, "preco": h["Close"].to_numpy(float) * posteriores,
                      "volume": (h["Volume"] * h["Close"]).to_numpy(float)})
    ev = []
    for d, v, s in zip(h["data"], h["Dividends"].fillna(0), h["Stock Splits"].fillna(0)):
        if v:   # dividendo do Yahoo vem ajustado por desdobramentos posteriores: volta à base da data
            ev.append({"data_ex": d, "tipo": "dinheiro", "evento": "DIVIDENDO", "valor": float(v), "fator": np.nan})
        if s and s != 1:
            ev.append({"data_ex": d, "tipo": "acoes", "evento": "DESDOBRAMENTO" if s > 1 else "GRUPAMENTO",
                       "valor": np.nan, "fator": float(s)})
    ev = pd.DataFrame(ev, columns=["data_ex", "tipo", "evento", "valor", "fator"])
    if len(ev):
        pos = dict(zip(p["data"], posteriores))
        m = ev["tipo"] == "dinheiro"
        ev.loc[m, "valor"] = ev.loc[m, "valor"] * ev.loc[m, "data_ex"].map(pos).fillna(1)
    return p, ev


# ================================================================== eventos e ajustes (cálculo próprio)
def _classe_isin(isin: str) -> str:
    """Espécie a partir do ISIN da B3 (BRPETRACNPR6 -> PN; BRTAEECDAM10 -> UNT)."""
    i = str(isin or "").upper()
    if len(i) < 11:
        return ""
    if i[6:10] == "CDAM":
        return "UNT"
    return {"ACNOR": "ON", "ACNPR": "PN", "ACNPA": "PNA", "ACNPB": "PNB", "ACNPC": "PNC", "ACNPD": "PND"}.get(i[6:11], "")


CLASSE_SUF = {"3": "ON", "4": "PN", "5": "PNA", "6": "PNB", "7": "PNC", "8": "PND", "11": "UNT"}


def eventos_br(prov: pd.DataFrame, precos_tk: pd.DataFrame) -> pd.DataFrame:
    """Eventos do papel, com a data ex = primeiro pregão depois da data-com.
    Fontes da B3: complemento recente (por ISIN) e histórico de proventos em dinheiro (por espécie ON/PN/UNT).
    O histórico da B3 às vezes lista um provento só na ON quando ON e PN recebem o mesmo valor; quando a espécie do
    papel não tem linha naquela data-com, usa-se a da ON (indicado em 'obs'). Units só usam linhas próprias."""
    vazio = pd.DataFrame(columns=["data_ex", "data_com", "tipo", "evento", "valor", "fator", "obs"])
    if prov.empty or precos_tk.empty:
        return vazio
    tk = str(precos_tk["ticker"].iloc[-1])
    raiz = str(precos_tk["raiz"].iloc[-1]) if "raiz" in precos_tk else tk[:4]
    alvo = CLASSE_SUF.get(tk[4:], "")
    isins = set(precos_tk["isin"].dropna().astype(str)) - {""}
    e = prov[prov["raiz"].eq(raiz) | prov["isin"].isin(isins)].copy()
    if e.empty:
        return vazio
    e["classe"] = [(_classe_isin(i) if str(i or "") else _n(c).replace(" ", ""))
                   for i, c in zip(e["isin"].fillna(""), e["classe_b3"].fillna(""))]
    e["classe"] = e["classe"].replace({"UNIT": "UNT", "UNITS": "UNT"})
    proprias = e[e["isin"].isin(isins) | (e["classe"] == alvo)]
    if alvo not in ("ON", "UNT", ""):
        on = e[(e["classe"] == "ON") & (e["tipo"] == "dinheiro")]
        chave = lambda x: x["data_com"].dt.strftime("%Y-%m-%d") + "|" + x["evento"]  # noqa: E731
        falta = on[~chave(on).isin(set(chave(proprias[proprias["tipo"] == "dinheiro"])))]
        if len(falta):
            falta = falta.assign(obs="valor da ON (a B3 listou o provento só na ON nesta data-com)")
            proprias = pd.concat([proprias, falta])
    e = proprias.assign(_v=proprias["valor"].round(6)).drop_duplicates(
        ["data_com", "tipo", "evento", "_v", "fator_b3"]).drop(columns="_v")
    datas = precos_tk["data"].sort_values().to_numpy()
    e = e[e["data_com"] >= pd.Timestamp(datas[0])]          # só eventos dentro da série de preços
    if e.empty:
        return vazio
    k = np.searchsorted(datas, e["data_com"].to_numpy(dtype="datetime64[ns]"), side="right")
    e["data_ex"] = [pd.Timestamp(datas[i]) if i < len(datas) else pd.NaT for i in k]
    e["fator"] = [fator_acoes_b3(ev, f) if t == "acoes" else np.nan for ev, f, t in zip(e["evento"], e["fator_b3"], e["tipo"])]
    e = e.dropna(subset=["data_ex"])
    return e[["data_ex", "data_com", "tipo", "evento", "valor", "fator", "obs"]].sort_values("data_ex")


def deflacionar(s: pd.Series, indice: pd.Series) -> pd.Series:
    """Série × índice de preços do último mês disponível ÷ índice do mês de cada data (moeda de hoje)."""
    if not len(indice) or s.empty:
        return s
    idx = indice.reindex(s.index.to_period("M")).ffill().bfill().to_numpy()
    return s * indice.iloc[-1] / idx


def ajustar(precos_tk: pd.DataFrame, eventos: pd.DataFrame, por_proventos: bool, por_eventos: bool,
            real: bool, indice: pd.Series) -> tuple[pd.Series, list[str]]:
    """Série de fechamento ajustada (cálculo próprio).
    - eventos: preços antes da data ex ÷ (novas ações por antiga);
    - proventos: preços antes da data ex × (1 − provento ÷ fechamento da data-com) — equivale a reinvestir o provento
      no próprio papel (retorno total); JCP pelo valor bruto;
    - real: preço × índice de preços do último mês disponível ÷ índice do mês da cotação."""
    s = precos_tk.set_index("data")["preco"].astype(float).sort_index()
    notas = []
    fator = pd.Series(1.0, index=s.index)
    if len(eventos):
        if por_eventos:
            for r in eventos[(eventos["tipo"] == "acoes") & eventos["fator"].notna()].itertuples():
                fator[fator.index < r.data_ex] /= r.fator
            ign = eventos[(eventos["tipo"] == "acoes") & eventos["fator"].isna()]
            if len(ign):
                notas.append("eventos em ações não aplicados (sem fator de quantidade): " +
                             ", ".join(sorted(set(ign["evento"]))))
        if por_proventos:
            dn = eventos[(eventos["tipo"] == "dinheiro") & (eventos["valor"] > 0)]
            for dex, g in dn.groupby("data_ex"):
                ant = s[s.index < dex]
                if ant.empty or ant.iloc[-1] <= 0:
                    continue
                f_ = 1 - g["valor"].sum() / ant.iloc[-1]
                if 0 < f_ < 1:
                    fator[fator.index < dex] *= f_
                else:
                    notas.append(f"provento de {pd.Timestamp(dex).date()} ignorado (maior que o preço: confira a fonte)")
    aj = s * fator
    if real and len(indice):
        aj = deflacionar(aj, indice)
        notas.append(f"valores em moeda de {indice.index[-1].strftime('%m/%Y')} (último índice de preços disponível)")
    return aj, notas


# ================================================================== comparação de desempenho (base 100)
def _serie_papel(ticker: str, eua: bool, a_prov: bool, a_ev: bool, real: bool) -> tuple[str, pd.Series]:
    """(papel usado, série ajustada) de um membro da cesta, com os mesmos ajustes do papel principal. No Brasil,
    usa o próprio ticker se houver cotação; senão, o papel mais líquido da empresa (mesma raiz)."""
    if eua:
        p, ev = precos_eua(ticker)
        if p.empty:
            return ticker, pd.Series(dtype=float)
        tk = ticker
    else:
        p = precos_br(str(ticker)[:4], _versao("precos_*.parquet"))
        if p.empty:
            return ticker, pd.Series(dtype=float)
        if ticker in set(p["ticker"]):
            tk = ticker
        else:
            liq = p[p["data"] >= p["data"].max() - pd.Timedelta(days=120)].groupby("ticker")["volume"].sum()
            tk = liq.idxmax() if len(liq) else p["ticker"].iloc[0]
    ptk = p[p["ticker"] == tk].sort_values("data")
    ev_tk = ev if eua else eventos_br(proventos_br(_versao("proventos.parquet")), ptk)
    s, _ = ajustar(ptk, ev_tk, a_prov, a_ev, real, indice_precos(eua))
    return tk, s


def _base100(x: pd.Series, d0, d1, folga_dias: int = 7) -> pd.Series | None:
    """Série com base 100 no último valor até d0 (no máximo folga_dias antes). None se a série começa depois."""
    x = x.dropna()
    x = x[~x.index.duplicated(keep="last")].sort_index()
    x = x[x.index <= d1]
    antes = x[x.index <= d0]
    if antes.empty or (d0 - antes.index[-1]).days > folga_dias or antes.iloc[-1] <= 0:
        return None
    y = x[x.index > d0] / antes.iloc[-1] * 100
    return pd.concat([pd.Series([100.0], index=[d0]), y])


def _estatisticas(y: pd.Series) -> dict:
    """Retorno no período, ao ano, volatilidade anualizada (retornos diários) e maior queda do topo ao fundo."""
    y = y.dropna()
    if len(y) < 2:
        return {}
    r = y.iloc[-1] / y.iloc[0] - 1
    anos = (y.index[-1] - y.index[0]).days / 365.25
    rd = np.log(y).diff().dropna()
    return {"Retorno no período": r,
            "Retorno ao ano": (1 + r) ** (1 / anos) - 1 if anos >= 1 and r > -1 else np.nan,
            "Volatilidade (a.a.)": rd.std() * np.sqrt(252) if len(rd) > 20 else np.nan,
            "Maior queda (topo ao fundo)": (y / y.cummax() - 1).min()}


def _grafico_comparacao(serie: pd.Series, tk: str, sel_ref: list, sel_cesta: list, opc_cesta: dict, eua: bool,
                        a_prov: bool, a_ev: bool, real: bool, chave: str, desc: str):
    """Desenha o gráfico base 100 (papel × índices × cesta) e a tabela de estatísticas. Devolve None (já desenhou)."""
    import referencias as ref
    if len(serie) < 2:
        st.info("Poucas cotações no período para comparar.")
        return None
    d0, d1 = serie.index[0], serie.index[-1]
    ind_precos = indice_precos(eua)
    linhas, estilos, avisos, fontes = {}, {}, [], []
    linhas[tk] = _base100(serie, d0, d1)
    estilos[tk] = dict(width=2.6, color="#2563eb")

    # índices de referência
    if sel_ref:
        R = referencias_eua() if eua else referencias_br(_versao("indices.parquet"))
        paleta = ["#6b7280", "#d97706", "#16a34a", "#9333ea", "#0891b2", "#be123c"]
        for i, nome in enumerate(sel_ref):
            g = R[R["indice"] == nome]
            if g.empty:
                avisos.append(f"{nome}: série indisponível agora")
                continue
            x = pd.Series(g["fech"].to_numpy(float), index=pd.to_datetime(g["data"]))
            if real:
                x = deflacionar(x.sort_index(), ind_precos)
            y = _base100(x, d0, d1)
            if y is None:
                avisos.append(f"{nome}: sem dado no início do período ({d0.strftime('%d/%m/%Y')})")
                continue
            linhas[nome] = y
            estilos[nome] = dict(width=1.6, dash="dash", color=paleta[i % len(paleta)])
            fonte = str(g["fonte"].dropna().iloc[-1]) if g["fonte"].notna().any() else ""
            fontes.append(f"{nome} — {fonte or 'fonte'}: {ref.NOTAS.get(nome, '')}")

    # cesta de empresas: igual peso no início, sem rebalancear
    membros = {}
    if sel_cesta:
        with st.spinner("Montando a cesta…"):
            for rot in sel_cesta:
                try:
                    tk_m, x = _serie_papel(opc_cesta[rot], eua, a_prov, a_ev, real)
                except Exception as e:  # noqa: BLE001
                    avisos.append(f"{rot}: erro ao ler cotações ({type(e).__name__})")
                    continue
                y = _base100(x, d0, d1) if len(x) else None
                if y is None:
                    avisos.append(f"{tk_m}: fora da cesta (sem cotação no início do período)")
                    continue
                membros[tk_m] = y
        if membros:
            datas = serie.index
            m = pd.concat({k: v.reindex(v.index.union(datas)).ffill().reindex(datas) for k, v in membros.items()},
                          axis=1)
            nome_c = f"Cesta ({len(membros)})"
            linhas[nome_c] = m.mean(axis=1)
            estilos[nome_c] = dict(width=2.4, color="#dc2626")
    ver_ind = bool(membros) and st.checkbox("Mostrar cada empresa da cesta", value=False, key=f"{chave}_cesta_ind")

    fig = go.Figure()
    if ver_ind:
        for k, y in membros.items():
            fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name=k, opacity=0.55,
                                     line=dict(width=1, dash="dot"), legendgroup="membros",
                                     hovertemplate="%{x|%d/%m/%Y}: %{y:.1f}<extra>" + k + "</extra>"))
    for k, y in linhas.items():
        fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name=k, line=estilos[k],
                                 hovertemplate="%{x|%d/%m/%Y}: %{y:.1f}<extra>" + k + "</extra>"))
    fig.add_hline(y=100, line=dict(width=0.8, color="#9ca3af"))
    fig.update_layout(height=440, margin=dict(t=40, b=20, l=10, r=10), legend=dict(orientation="h", y=-0.15),
                      hovermode="x unified",
                      title=f"Desempenho base 100 em {d0.strftime('%d/%m/%Y')}" + (" — valores reais" if real else ""),
                      yaxis_title=f"Base 100 = {d0.strftime('%d/%m/%Y')}")
    st.plotly_chart(fig, width="stretch", key=f"{chave}_fig")

    # estatísticas no período (cálculo próprio)
    est = pd.DataFrame({k: _estatisticas(y) for k, y in linhas.items()}).T
    if ver_ind:
        est = pd.concat([est, pd.DataFrame({k: _estatisticas(y) for k, y in membros.items()}).T])
    if len(est) and tk in est.index:
        est["Diferença de retorno do papel (p.p.)"] = (est.loc[tk, "Retorno no período"] - est["Retorno no período"]) * 100
        est.loc[tk, "Diferença de retorno do papel (p.p.)"] = np.nan
        st.dataframe(est, width="stretch", column_config={
            c: st.column_config.NumberColumn(c, format="percent") for c in
            ("Retorno no período", "Retorno ao ano", "Volatilidade (a.a.)", "Maior queda (topo ao fundo)")} | {
            "Diferença de retorno do papel (p.p.)": st.column_config.NumberColumn(format="%+.1f")})
    ret_total = [n for n in sel_ref if "retorno total" in ref.NOTAS.get(n, "") or n in ("Ibovespa", "SMLL (Small Cap)")]
    st.caption(
        f"Base 100 no primeiro pregão do período ({d0.strftime('%d/%m/%Y')}); papel e cesta {desc}. "
        + ("Cesta: igual peso na data-base, sem rebalancear (média das séries base 100). " if membros else "")
        + ("⚠️ Para comparar com índice de retorno total (" + ", ".join(ret_total) + "), ligue 'Ajustar por "
           "proventos': sem isso o papel fica sem os dividendos e o índice com eles. " if ret_total and not a_prov else "")
        + ("Todas as séries corrigidas pelo mesmo índice de preços. " if real else "")
        + ("Fontes: " + "; ".join(fontes) + ". " if fontes else "")
        + "Base 100, estatísticas e cesta: cálculo próprio."
        + (" Fora do gráfico: " + "; ".join(avisos) + "." if avisos else ""))
    return None


# ================================================================== tela: cotação, valor de mercado e EV
def secao_cotacao(raiz: str, cnpj: str, nome: str, eua: bool = False, ticker_eua: str | None = None,
                  vm_ev_eua: pd.DataFrame | None = None, moeda: str = "R$", chave: str = "cot",
                  universo: dict | None = None, cesta_padrao: list | None = None, vm_ev: bool = True):
    """vm_ev=False: não desenha o gráfico simples de valor de mercado e EV (a aba Empresa usa o gráfico com
    sobreposições do app). universo: {rótulo 'TICKER — Empresa': ticker} das empresas que podem entrar na cesta de comparação;
    cesta_padrao: rótulos já escolhidos como cesta na aba (pré-selecionados)."""
    st.subheader("Cotação, valor de mercado e EV")
    if eua:
        if not ticker_eua:
            st.info("Sem ticker para esta empresa.")
            return
        try:
            p, ev = precos_eua(ticker_eua)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Não consegui baixar as cotações do Yahoo Finance agora ({e}). Tente de novo em alguns minutos.")
            return
        if p.empty:
            st.info("Yahoo Finance não devolveu cotações para este ticker.")
            return
        tickers = [ticker_eua]
    else:
        p = precos_br(raiz, _versao("precos_*.parquet"))
        if p.empty:
            st.info("Cotações diárias ainda não geradas (saidas/mercado/precos_<ano>.parquet): aparecem depois da "
                    "próxima execução do coletor setorial.")
            return
        liq = p[p["data"] >= p["data"].max() - pd.Timedelta(days=120)].groupby("ticker")["volume"].sum()
        tickers = sorted(p["ticker"].unique(), key=lambda t: -liq.get(t, 0))
        prov = proventos_br(_versao("proventos.parquet"))
    c1, c2, c3, c4 = st.columns([1.3, 1.2, 1.2, 1.2])
    tk = c1.selectbox("Papel", tickers, key=f"{chave}_tk",
                      help="Ordenados pelo volume negociado nos últimos 120 dias (o primeiro é o mais líquido).")
    a_prov = c2.toggle("Ajustar por proventos", value=False, key=f"{chave}_prov",
                       help="Dividendos, JCP (bruto) e rendimentos: preço antes da data ex × (1 − provento ÷ preço da "
                            "data-com). Mostra o retorno total, com reinvestimento no próprio papel.")
    a_ev = c3.toggle("Ajustar por desdobramentos, grupamentos e bonificações", value=True, key=f"{chave}_ev")
    real = c4.toggle("Valores reais (moeda de hoje)", value=False, key=f"{chave}_real",
                     help=("Corrige pelo CPI-U (BLS/FRED)" if eua else "Corrige pelo IPCA (IBGE, via Banco Central)")
                          + " até o último mês divulgado.")
    ptk = p[p["ticker"] == tk].sort_values("data")
    ev_tk = ev if eua else eventos_br(prov, ptk)
    serie, notas = ajustar(ptk, ev_tk, a_prov, a_ev, real, indice_precos(eua))
    ini = st.select_slider("Período", options=["1 ano", "3 anos", "5 anos", "Desde 2015"], value="Desde 2015",
                           key=f"{chave}_jan")
    anos = {"1 ano": 1, "3 anos": 3, "5 anos": 5}.get(ini)
    if anos:
        serie = serie[serie.index >= serie.index.max() - pd.DateOffset(years=anos)]
    desc = (("ajustado por proventos" if a_prov else "") + (" e " if a_prov and a_ev else "") +
            ("ajustado por eventos" if a_ev else "")) or "sem ajuste (preço negociado na data)"
    # ---- comparação de desempenho: índices de referência e cesta de empresas (base 100)
    import referencias as ref
    nomes_ref = list(ref.EUA if eua else ref.BR)
    proprio = (lambda t: t == ticker_eua) if eua else (lambda t: str(t)[:4] == raiz)
    opc_cesta = {r: t for r, t in (universo or {}).items() if t and not proprio(t)}
    k1, k2 = st.columns([1, 1.6])
    sel_ref = k1.multiselect(
        "Comparar com índices", nomes_ref, key=f"{chave}_refs",
        help="; ".join(f"{n}: {ref.NOTAS.get(n, '')}" for n in nomes_ref) + ". Com algo selecionado, o gráfico passa "
             "para base 100 no primeiro pregão do período.")
    sel_cesta = k2.multiselect(
        "Comparar com cesta de empresas", sorted(opc_cesta),
        default=[r for r in (cesta_padrao or []) if r in opc_cesta], key=f"{chave}_cesta_cmp",
        help="Carteira de igual peso montada no primeiro pregão do período e mantida sem rebalancear (média das "
             "séries base 100). Cada papel segue os mesmos ajustes escolhidos acima; no Brasil, o papel mais líquido "
             "de cada empresa.")
    if sel_ref or sel_cesta:
        fig = _grafico_comparacao(serie, tk, sel_ref, sel_cesta, opc_cesta, eua, a_prov, a_ev, real, chave, desc)
    else:
        fig = go.Figure(go.Scatter(x=serie.index, y=serie.values, mode="lines", name=tk, line=dict(width=1.6)))
        if len(ev_tk):
            e_vis = ev_tk[(ev_tk["data_ex"] >= serie.index.min())]
            for tipo, simb, cor, rot in (("dinheiro", "triangle-down", "#16a34a", "Provento (data ex)"),
                                         ("acoes", "diamond", "#d97706", "Evento em ações (data ex)")):
                e_ = e_vis[e_vis["tipo"] == tipo]
                if len(e_):
                    y_ = serie.reindex(e_["data_ex"]).to_numpy()
                    txt = [f"{r.evento}: " + (f"{moeda} {r.valor:,.4f}".replace(",", "X").replace(".", ",").replace("X", ".")
                                             if tipo == "dinheiro" else f"fator {r.fator:g} ação(ões) por ação")
                           for r in e_.itertuples()]
                    fig.add_trace(go.Scatter(x=e_["data_ex"], y=y_, mode="markers", name=rot, text=txt,
                                             hovertemplate="%{x|%d/%m/%Y}<br>%{text}<extra></extra>",
                                             marker=dict(symbol=simb, size=8, color=cor)))
        fig.update_layout(height=420, margin=dict(t=40, b=20, l=10, r=10), legend=dict(orientation="h", y=-0.15),
                          title=f"{tk}: fechamento {desc}" + (" — valores reais" if real else ""),
                          yaxis_title=moeda + (" de hoje" if real else ""))
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=f"{chave}_fig")
    if len(serie) > 1:
        r_tot = serie.iloc[-1] / serie.iloc[0] - 1
        anos_ = (serie.index[-1] - serie.index[0]).days / 365.25
        st.caption(f"Variação no período: {r_tot:+.1%}".replace(".", ",") +
                   (f" ({(1 + r_tot) ** (1 / anos_) - 1:+.1%} ao ano)".replace(".", ",") if anos_ >= 1 and r_tot > -1 else "")
                   + f" · {desc}" + (" · valores reais" if real else "") + ".")
    st.caption(("Fonte: Yahoo Finance (cotações, dividendos e desdobramentos). " if eua else
                "Fonte: série histórica da B3 (COTAHIST, fechamento sem ajuste) e proventos da página de empresas "
                "listadas da B3 (data-com, valor bruto por ação). ") +
               "Ajustes e correção pela inflação: cálculo próprio. " + " ".join(n.capitalize() + "." for n in notas))
    if len(ev_tk):
        with st.expander(f"Proventos e eventos do papel ({len(ev_tk)})"):
            vis = ev_tk.sort_values("data_ex", ascending=False).copy()
            for c in ("data_ex", "data_com"):
                if c in vis:
                    vis[c] = pd.to_datetime(vis[c]).dt.date
            st.dataframe(vis, hide_index=True, width="stretch", column_config={
                "data_ex": "Data ex", "data_com": "Data-com", "tipo": "Tipo", "evento": "Evento",
                "valor": st.column_config.NumberColumn(f"Valor por ação ({moeda})", format="%.6f"),
                "fator": st.column_config.NumberColumn("Ações por ação antiga", format="%.4f"), "obs": "Observação"})
            if not eua:
                anual = ev_tk[ev_tk["tipo"] == "dinheiro"].assign(ano=lambda x: x["data_ex"].dt.year) \
                    .groupby("ano")["valor"].sum()
                if len(anual):
                    fig2 = go.Figure(go.Bar(x=anual.index, y=anual.values, marker_color="#16a34a"))
                    fig2.update_layout(height=260, margin=dict(t=30, b=20, l=10, r=10),
                                       title=f"Proventos por ação por ano da data ex ({moeda}, sem ajuste por eventos)")
                    st.plotly_chart(fig2, width="stretch", key=f"{chave}_prov_ano")

    # ---- valor de mercado e EV diários
    if not vm_ev:
        return
    v = vm_ev_eua if eua else vm_ev_br(cnpj, _versao("vm_ev_*.parquet"))
    if v is None or v.empty:
        return
    v = v.sort_values("data")
    if anos:
        v = v[v["data"] >= v["data"].max() - pd.DateOffset(years=anos)]
    cols = [c for c in ("valor_mercado", "ev_com_arrend", "ev_sem_arrend") if c in v and v[c].notna().any()]
    nomes = {"valor_mercado": "Valor de mercado", "ev_com_arrend": "EV c/ arrendamento", "ev_sem_arrend": "EV s/ arrendamento"}
    sel = st.multiselect("Valor de mercado e EV", cols, default=cols[:2], format_func=nomes.get, key=f"{chave}_vmev")
    fig3 = go.Figure()
    fat = 1.0
    if real:
        idx = indice_precos(eua)
        if len(idx):
            fat = idx.iloc[-1] / idx.reindex(v["data"].dt.to_period("M")).ffill().bfill().to_numpy()
    for c in sel:
        fig3.add_trace(go.Scatter(x=v["data"], y=v[c].to_numpy(float) * fat / 1000, mode="lines", name=nomes[c]))
    fig3.update_layout(height=360, margin=dict(t=40, b=20, l=10, r=10), legend=dict(orientation="h", y=-0.2),
                       title=f"{moeda} bilhões" + (" de hoje" if real else ""), yaxis_title=f"{moeda} bi")
    st.plotly_chart(fig3, width="stretch", key=f"{chave}_vmev_fig")
    st.caption("Valor de mercado diário = Σ classes (ações vigentes em cada data × fechamento da classe). EV = valor de "
               "mercado + dívida líquida + não controladores do último ITR/DFP já divulgado em cada data (ponto no "
               "tempo). Cálculo próprio." if not eua else
               "Pontos de fim de trimestre fiscal e último pregão (os EUA não têm série diária de ações na base).")


# ================================================================== tela: mapa de calor
PESOS = {"vm_fim": "valor de mercado", "liq": "liquidez diária"}


def mapa_calor(v: pd.DataFrame, rotulo_periodo: str, moeda: str = "R$", chave: str = "mapa", peso: str = "vm_fim",
               marcas: dict | None = None):
    """v: colunas rotulo, setor, subsetor, vm_fim (milhões), variacao e, opcional, liq (volume médio diário, milhões).
    peso: 'vm_fim' (área = valor de mercado) ou 'liq' (área = liquidez diária). marcas: {índice: variação} para a
    régua de cores."""
    v = v.dropna(subset=["variacao", peso])
    v = v[v[peso] > 0].copy()
    if v.empty:
        st.info("Sem dados para o mapa de calor" + (" (liquidez diária ainda não disponível para estas empresas)."
                                                    if peso == "liq" else "."))
        return
    c1, c2 = st.columns([1, 1])
    nivel = c1.radio("Agrupar por", ["Setor", "Setor e subsetor"], horizontal=True, key=f"{chave}_niv")
    n_max = c2.slider(f"Empresas no mapa (as de maior {PESOS[peso]})", min(30, len(v)), max(30, len(v)),
                      min(150, len(v)), 10, key=f"{chave}_n")
    v = v.nlargest(n_max, peso)
    if "liq" not in v.columns:
        v["liq"] = np.nan
    for c_, vazio in (("setor", "Sem setor"), ("subsetor", "—"), ("rotulo", "?")):
        v[c_] = v[c_].astype("object").where(v[c_].notna(), vazio).astype(str).replace({"": vazio, "nan": vazio})
    v["tk"] = v["rotulo"].astype(str).str.split(" — ").str[0]
    v["vm_ini"] = v["vm_fim"] / (1 + v["variacao"])

    def pond(g):
        if peso == "vm_fim":                               # Σ valor final ÷ Σ valor inicial − 1
            return g["vm_fim"].sum() / g["vm_ini"].sum() - 1
        return float(np.average(g["variacao"], weights=g["liq"]))     # média ponderada pela liquidez

    def soma(g):
        return g[peso].sum()

    ids, par, lab, val, cor, hov, vms, lqs = [], [], [], [], [], [], [], []
    for s_, gs in v.groupby("setor"):
        ids.append(f"S|{s_}"); par.append(""); lab.append(s_); val.append(soma(gs)); cor.append(pond(gs))
        hov.append(f"{len(gs)} empresas"); vms.append(gs["vm_fim"].sum()); lqs.append(gs["liq"].sum())
        if nivel == "Setor e subsetor":
            for ss, gss in gs.groupby("subsetor"):
                ids.append(f"SS|{s_}|{ss}"); par.append(f"S|{s_}"); lab.append(ss); val.append(soma(gss))
                cor.append(pond(gss)); hov.append(f"{len(gss)} empresas")
                vms.append(gss["vm_fim"].sum()); lqs.append(gss["liq"].sum())
        for r in gs.itertuples():
            ids.append(f"E|{r.rotulo}"); par.append(f"SS|{s_}|{r.subsetor}" if nivel == "Setor e subsetor" else f"S|{s_}")
            lab.append(r.tk); val.append(getattr(r, peso)); cor.append(r.variacao); hov.append(str(r.rotulo))
            vms.append(r.vm_fim); lqs.append(r.liq)
    lim = float(np.nanquantile(np.abs(v["variacao"]), 0.9)) or 0.01
    marcas = {k: x for k, x in (marcas or {}).items() if x is not None and np.isfinite(x)}
    lim = max(lim, *(abs(x) * 1.15 for x in marcas.values())) if marcas else lim   # índice sempre dentro da régua
    liq_txt = np.array([f"{moeda} {x:,.1f} mi/dia" if pd.notna(x) and x > 0 else "n/d" for x in lqs], dtype=object)
    fig = go.Figure(go.Treemap(
        ids=ids, parents=par, labels=lab, values=val, branchvalues="total",
        customdata=np.column_stack([cor, hov, np.array(vms, dtype=float) / 1000, liq_txt]),
        texttemplate="<b>%{label}</b><br>%{customdata[0]:+.2%}",
        hovertemplate="<b>%{label}</b><br>%{customdata[1]}<br>Variação: %{customdata[0]:+.2%}<br>"
                      f"Valor de mercado: {moeda} " + "%{customdata[2]:,.1f} bi<br>"
                      "Liquidez média: %{customdata[3]}<extra></extra>",
        marker=dict(colors=cor, colorscale=ESCALA, cmid=0, cmin=-lim, cmax=lim, showscale=False),
        tiling=dict(pad=1), pathbar=dict(visible=True)))
    fig.update_layout(height=640, margin=dict(t=30, b=10, l=10, r=10),
                      title=f"Mapa de calor — {rotulo_periodo} — área: {PESOS[peso]}")
    st.plotly_chart(fig, width="stretch", key=f"{chave}_fig")
    regua(lim, marcas, chave=f"{chave}_regua")
    if peso == "vm_fim":
        txt = ("Área = valor de mercado no pregão final. Setores e subsetores: variação ponderada pelo valor de mercado "
               "(Σ valor final ÷ Σ valor inicial − 1).")
    else:
        txt = (f"Área = liquidez diária: volume financeiro médio dos 21 pregões até a data final ({moeda} milhões/dia, "
               "todas as classes de ações somadas). Setores e subsetores: média das variações ponderada pela liquidez.")
    st.caption(txt + " Cor = variação no período; a régua abaixo do mapa é a escala de cores (saturada no percentil 90 "
               "das variações absolutas, ampliada se preciso para caber os índices), com a variação do(s) índice(s) "
               "de referência no mesmo período. Clique num setor para ampliar. Cálculo próprio.")


ESCALA = [[0, "#b91c1c"], [0.5, "#3f3f46"], [1, "#15803d"]]
CORES_INDICE = {"Ibovespa": "#f59e0b", "S&P 500": "#38bdf8", "Nasdaq Composite": "#c084fc"}


def regua(lim: float, marcas: dict, chave: str = "regua"):
    """Régua horizontal da escala de cores do mapa (−lim a +lim) com uma marcação por índice de referência."""
    x = np.linspace(-lim, lim, 241)
    fig = go.Figure(go.Heatmap(x=x, y=[0], z=[x], colorscale=ESCALA, zmid=0, zmin=-lim, zmax=lim, showscale=False,
                               hovertemplate="%{x:+.2%}<extra></extra>"))
    fig.add_vline(x=0, line_color="#e5e7eb", line_width=1)
    for k, (nome, r) in enumerate(sorted(marcas.items(), key=lambda t: t[1])):
        cor = CORES_INDICE.get(nome, "#facc15")
        fig.add_shape(type="line", x0=r, x1=r, y0=-0.5, y1=0.5, line=dict(color=cor, width=3))
        fig.add_trace(go.Scatter(x=[r], y=[0.5], mode="markers", marker=dict(symbol="triangle-down", size=13, color=cor,
                                 line=dict(color="white", width=1)), name=nome, showlegend=False,
                                 hovertemplate=f"{nome}: {r:+.2%}<extra></extra>"))
        fig.add_annotation(x=r, y=0.5, yshift=14 + 16 * (k % 2), text=f"<b>{nome} {r:+.2%}</b>", showarrow=False,
                           font=dict(color=cor, size=12))
    fig.update_layout(height=120 if marcas else 80, margin=dict(t=48 if marcas else 6, b=24, l=10, r=10),
                      xaxis=dict(tickformat=".1%", range=[-lim, lim], showgrid=False, zeroline=False),
                      yaxis=dict(visible=False, range=[-0.5, 0.5]))
    st.plotly_chart(fig, width="stretch", key=chave, config={"displayModeBar": False})


# ================================================================== tela: estrutura societária
def _rot(t, largura=26):
    return "\\n".join(textwrap.wrap(str(t).replace('"', "'"), largura)) or "?"


def _col(df, *ps, ex=()):
    nrm = lambda c: unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode().lower()  # noqa: E731
    return next((c for c in df.columns if all(p in nrm(c) for p in ps) and not any(x in nrm(c) for x in ex)), None)


# ================================================================== ações emitidas e em tesouraria
@st.cache_data(max_entries=1, show_spinner=False)
def capital_br(versao: tuple = ()) -> pd.DataFrame:
    a = MERC / "acoes_capital.parquet"
    if not a.exists():
        return pd.DataFrame()
    c = pd.read_parquet(a)
    c["data"] = pd.to_datetime(c["data"])
    c["cnpj"] = c["cnpj"].astype(str).str.zfill(14)
    return c


def _capital_eua(b: pd.DataFrame | None, ticker: str) -> tuple[pd.DataFrame, bool]:
    """(série trimestral da SEC no formato da brasileira, True se os desdobramentos do Yahoo foram aplicados)."""
    if b is None or b.empty or "acoes_circulacao" not in b:
        return pd.DataFrame(), False
    c = pd.DataFrame({"data": pd.to_datetime(b["dt_fim_original" if "dt_fim_original" in b else "dt_fim"]).to_numpy(),
                      "fonte": "10-K/10-Q", "nota": "",
                      **{n: pd.to_numeric(b[o], errors="coerce").to_numpy(float) * 1e6 for n, o in
                         (("emitidas", "acoes_emitidas"), ("tesouraria", "acoes_tesouraria"),
                          ("circulacao", "acoes_circulacao"))}})
    c = c.dropna(subset=["circulacao", "emitidas"], how="all").sort_values("data").reset_index(drop=True)
    c["fator_eventos"], ok = 1.0, False
    if len(c) and ticker:
        try:
            p, ev = precos_eua(ticker)
            if len(p):
                e = ev[ev["tipo"] == "acoes"].rename(columns={"data_ex": "data"}) if len(ev) else ev
                s = p.drop_duplicates("data").set_index("data")["preco"].sort_index()
                c["fator_eventos"] = capital.ajustar_serie(c["data"], c["circulacao"].fillna(c["emitidas"]),
                                                           s.reindex(c["data"], method="ffill").to_numpy(float),
                                                           capital.juntar_eventos(e))
                ok = True
        except Exception:  # noqa: BLE001 — Yahoo fora do ar: mostra a série como informada
            pass
    return c, ok


def secao_acoes(cnpj: str, raiz: str, eua: bool = False, chave: str = "cap", base_eua: pd.DataFrame | None = None):
    """Total de ações emitidas e em tesouraria ao longo do tempo, um ponto por documento."""
    st.subheader("Ações emitidas e em tesouraria")
    tem_aj = True
    if eua:
        c, tem_aj = _capital_eua(base_eua, raiz)
    else:
        c = capital_br(_versao("acoes_capital.parquet"))
        c = c[c["cnpj"] == str(cnpj).zfill(14)].sort_values("data") if len(c) else c
    if c.empty:
        st.info("Sem quantidade de ações em tags padrão no balanço da SEC para esta empresa (ou base ainda não recoletada)."
                if eua else "Sem composição do capital para esta empresa, ou série ainda não gerada (aparece depois da "
                            "próxima execução do coletor setorial).")
        return
    aj = st.toggle("Ajustar por desdobramentos, grupamentos e bonificações", value=True, key=f"{chave}_aj",
                   disabled=not tem_aj,
                   help="Leva todas as datas à base de ações de hoje: o que sobra de variação é emissão, cancelamento ou "
                        "recompra. Desligado: quantidade como informada em cada documento.") and tem_aj
    k = c["fator_eventos"].to_numpy(float) if aj else np.ones(len(c))
    d = pd.DataFrame({"data": c["data"].to_numpy(), "fonte": c["fonte"].to_numpy(), "nota": c["nota"].to_numpy(),
                      **{n: c[n].to_numpy(float) * k / 1e6 for n in ("emitidas", "tesouraria", "circulacao")}})
    d["pct"] = d["tesouraria"] / d["emitidas"].where(d["emitidas"] > 0)
    br = lambda t: t.replace(",", "X").replace(".", ",").replace("X", ".")  # noqa: E731
    casas = 1 if d["circulacao"].abs().max() >= 10 or d["emitidas"].abs().max() >= 10 else 3
    mi = lambda v: br(f"{v:,.{casas}f} mi") if pd.notna(v) else "-"  # noqa: E731
    pc = lambda v, s="": br(f"{v:{s}.2%}") if pd.notna(v) else "-"  # noqa: E731
    u = d.iloc[-1]
    # variação das ações em circulação em 12 meses: documento de ~1 ano antes
    ant = d[(d["data"] - (u["data"] - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=25)]
    var = u["circulacao"] / ant["circulacao"].iloc[-1] - 1 if len(ant) and ant["circulacao"].iloc[-1] > 0 else np.nan
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Emitidas ({pd.Timestamp(u['data']).strftime('%d/%m/%Y')})", mi(u["emitidas"]))
    m2.metric("Em tesouraria", mi(u["tesouraria"]))
    m3.metric("Tesouraria ÷ emitidas", pc(u["pct"]))
    m4.metric("Ações em circulação em 12 meses" + (" (ajustado)" if aj else ""), pc(var, "+"),
              help="Variação de emitidas − tesouraria contra o documento de um ano antes. Positivo = diluição; negativo = "
                   "recompra ou cancelamento líquidos.")
    g1, g2 = st.columns([1.6, 1])
    fig = go.Figure()
    ht = "%{y:,.2f} mi<extra>%{fullData.name}</extra>"
    # sem tesouraria informada, a barra mostra o total emitido (não supõe tesouraria zero)
    fig.add_trace(go.Bar(x=d["data"], y=d["circulacao"].fillna(d["emitidas"]), name="Em circulação", hovertemplate=ht,
                         marker_color="#4C78A8"))
    fig.add_trace(go.Bar(x=d["data"], y=d["tesouraria"], name="Em tesouraria", hovertemplate=ht, marker_color="#F58518"))
    fig.add_trace(go.Scatter(x=d["data"], y=d["emitidas"], name="Emitidas (total)", mode="lines", hovertemplate=ht,
                             line=dict(color="#9ca3af", width=1.5)))
    fig.update_layout(title="Ações emitidas = em circulação + em tesouraria (milhões)", barmode="stack", height=380,
                      hovermode="x unified", legend=dict(orientation="h", y=-0.2), margin=dict(t=40, b=20, l=10, r=10))
    g1.plotly_chart(fig, width="stretch", key=f"{chave}_fig")
    fig = go.Figure(go.Scatter(x=d["data"], y=d["pct"], mode="lines+markers", line=dict(color="#F58518"),
                               hovertemplate="%{y:.2%}<extra></extra>"))
    fig.update_layout(title="Ações em tesouraria (% das emitidas)", height=380, margin=dict(t=40, b=20, l=10, r=10))
    fig.update_yaxes(tickformat=".1%", rangemode="tozero")
    g2.plotly_chart(fig, width="stretch", key=f"{chave}_pct")
    if aj:
        v = d["emitidas"].fillna(d["circulacao"])
        r = np.log((v / v.shift(1)).where(lambda x: x > 0)).abs()
        saltos = [pd.Timestamp(x).strftime("%m/%Y") for x in d.loc[r > np.log(1.8), "data"]]
        if saltos:
            st.caption(f"⚠️ Variação de 1,8x ou mais sem evento societário identificado em {', '.join(saltos)}: pode ser "
                       "emissão, fusão ou erro no documento. Confira antes de ler como diluição.")
    st.caption("Fonte: balanço do 10-K/10-Q (SEC). Sem a tag de tesouraria, tesouraria = emitidas − em circulação. Muitas "
               "empresas cancelam o que recompram: tesouraria zero não significa ausência de recompra. Ajuste por "
               "desdobramentos: Yahoo Finance, cálculo próprio."
               + ("" if tem_aj else " Desdobramentos indisponíveis agora: série como informada.") if eua else
               "Fonte: CVM. Desde 2020, composição do capital de cada ITR/DFP; antes, uma foto por ano do Formulário de "
               "Referência (capital social e posição acionária), posicionada em 30/06; sem tesouraria informada, a barra "
               "mostra só o total emitido. Em circulação = emitidas − tesouraria (não é o free float). Ajuste por eventos: "
               "cálculo próprio, com a lista da B3 e, onde ela falha, preço e documentos; bonificação pequena fora da lista "
               "da B3 aparece como emissão.")
    with st.expander("Tabela por documento"):
        t = c.assign(data=c["data"].dt.date)
        cols = {"data": "Data", "fonte": "Documento", "emitidas_on": "Emitidas ON", "emitidas_pn": "Emitidas PN",
                "tesouraria_on": "Tesouraria ON", "tesouraria_pn": "Tesouraria PN", "emitidas": "Emitidas",
                "tesouraria": "Tesouraria", "circulacao": "Em circulação", "fator_eventos": "Fator para a base de hoje",
                "nota": "Nota"}
        t = t[[x for x in cols if x in t]].rename(columns=cols).iloc[::-1]
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            **{x: st.column_config.NumberColumn(x, format="%,.0f") for x in list(cols.values())[2:9] if x in t},
            "Fator para a base de hoje": st.column_config.NumberColumn(format="%.6g")})
        st.caption("Quantidades como informadas em cada data (em unidades), antes do ajuste por eventos.")
        st.download_button("⬇️ Ações emitidas e em tesouraria (CSV)",
                           t.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                           file_name=f"acoes_{raiz}.csv", mime="text/csv", key=f"{chave}_csv")


def secao_estrutura(cnpj: str, nome: str, eua: bool = False, chave: str = "soc"):
    st.subheader("Estrutura societária")
    if eua:
        st.info("Ainda não disponível para empresas americanas: a SEC não publica a posição acionária em formato "
                "estruturado como o Formulário de Referência da CVM (13D/13G e proxy statements são texto livre).")
        return
    a, d = acionistas_br(_versao("acionistas.parquet", "distribuicao_capital.parquet"))
    if a.empty:
        st.info("Estrutura societária ainda não coletada (saidas/mercado/acionistas.parquet; workflow 'mercado').")
        return
    b = a[a["cnpj"] == str(cnpj).zfill(14)].copy()
    if b.empty:
        st.info("A companhia não tem posição acionária no Formulário de Referência dos últimos anos.")
        return
    c_nome = _col(b, "acionista", ex=("cpf", "cnpj", "tipo", "id", "controlador", "residente", "relacion", "acordo",
                                      "nacionalidade", "estado", "pais", "data", "quantidade", "percentual"))
    c_id, c_pai = _col(b, "id", "acionista", ex=("relacion",)), _col(b, "relacion")
    c_pct = _col(b, "percentual", "total")
    c_on, c_pn = _col(b, "percentual", "ordinaria"), _col(b, "percentual", "preferencial")
    c_ctrl, c_ref = _col(b, "controlador"), _col(b, "data", "referencia")
    if not (c_nome and c_pct):
        st.warning(f"Formato inesperado do FRE (colunas: {list(b.columns)[:10]}…).")
        return
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")  # noqa: E731
    b["pct"] = num(b[c_pct])
    b["pct_on"] = num(b[c_on]) if c_on else np.nan
    b["pct_pn"] = num(b[c_pn]) if c_pn else np.nan
    b["ctrl"] = b[c_ctrl].astype(str).str.upper().str.startswith("S") if c_ctrl else False
    b["nm"] = b[c_nome].astype(str).str.strip()
    b = b[~b["nm"].map(_n).str.contains(r"TESOURARIA|^OUTROS$|^TOTAL$", regex=True)]
    ref = b[c_ref].iloc[0] if c_ref else ""
    # nível 1 = acionistas diretos da companhia (sem acionista relacionado); níveis seguintes = acionistas dos acionistas
    pai_de = {str(i): str(p).strip() for i, p in zip(b[c_id], b[c_pai])} if c_id and c_pai else {}

    def nivel(i, k=0):
        p_ = pai_de.get(i, "")
        return 1 if p_ in ("", "nan", "None", "0") or p_ not in pai_de or k > 10 else 1 + nivel(p_, k + 1)

    b["idac"] = b[c_id].astype(str) if c_id else b.index.astype(str)
    b["nv"] = [nivel(i) for i in b["idac"]] if c_id else 1
    diretos = b[b["nv"] == 1]
    # free float informado no FRE (ações em circulação)
    ff = np.nan
    if len(d):
        dd = d[d["cnpj"] == str(cnpj).zfill(14)]
        c_ff = _col(dd, "percentual", "total", "circulacao") if len(dd) else None
        if c_ff:
            ff = num(dd[c_ff]).dropna().iloc[-1] if num(dd[c_ff]).notna().any() else np.nan
    k1, k2 = st.columns([1.25, 1])
    with k1:
        niveis = st.slider("Níveis da cadeia de controle", 1, 4, 2, key=f"{chave}_niv")
        pct_min = st.slider("Participação mínima nos níveis acima do 1º (%)", 0.0, 50.0, 5.0, 1.0, key=f"{chave}_min")
        nomes_id = dict(zip(b[c_id].astype(str), b["nm"])) if c_id else {}
        linhas = ['digraph G {', 'rankdir=BT; bgcolor="transparent"; nodesep=0.25; ranksep=0.45;',
                  'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#888888", '
                  'fillcolor="#F4F4F4", fontcolor="#222222"];',
                  'edge [color="#888888", fontname="Helvetica", fontsize=9, fontcolor="#555555"];',
                  f'"{_rot(nome)}" [fillcolor="#1f77b4", fontcolor="white", penwidth=2, fontsize=12];']
        incl, vistos = set(), set()
        for r in b.sort_values(["nv", "pct"], ascending=[True, False]).itertuples():
            i = str(r.idac)
            pai = pai_de.get(i, "")
            if r.nv > niveis or pd.isna(r.pct) or r.pct <= 0 or (r.nv > 1 and (r.pct < pct_min or pai not in incl)):
                continue
            incl.add(i)
            o, d_ = _rot(r.nm), _rot(nomes_id.get(pai, nome) if r.nv > 1 else nome)
            if (o, d_) in vistos or o == d_:
                continue
            vistos.add((o, d_))
            if r.ctrl:
                linhas.append(f'"{o}" [color="#1f77b4", penwidth=2];')
            lab = f"{r.pct:.1f}%".replace(".", ",")
            linhas.append(f'"{o}" -> "{d_}" [label="{lab}"{", penwidth=2" if r.ctrl else ""}];')
        if pd.notna(ff):
            linhas.append(f'"Free float (FRE)" [fillcolor="#E8F5E9"]; "Free float (FRE)" -> "{_rot(nome)}" '
                          f'[label="{str(round(ff, 1)).replace(".", ",")}%", style=dashed];')
        linhas.append("}")
        if len(vistos):
            st.graphviz_chart("\n".join(linhas), width="stretch")
        else:
            st.info("Sem acionistas com participação informada.")
    with k2:
        dir_ = diretos.groupby("nm", as_index=False).agg(pct=("pct", "max"), pct_on=("pct_on", "max"),
                                                           pct_pn=("pct_pn", "max"), ctrl=("ctrl", "max"))
        dir_ = dir_.sort_values("pct", ascending=False)
        resto = 100 - dir_["pct"].sum()
        fat = dir_[["nm", "pct"]].copy()
        if resto > 0.05:
            fat = pd.concat([fat, pd.DataFrame({"nm": ["Demais acionistas / mercado"], "pct": [resto]})])
        fig = go.Figure(go.Pie(labels=fat["nm"].str.slice(0, 40), values=fat["pct"], hole=0.5, sort=False,
                               textinfo="percent", hovertemplate="%{label}: %{value:.2f}%<extra></extra>"))
        fig.update_layout(height=340, margin=dict(t=30, b=10, l=10, r=10), showlegend=True,
                          legend=dict(orientation="h", y=-0.1, font=dict(size=10)),
                          title="Capital total — acionistas diretos")
        st.plotly_chart(fig, width="stretch", key=f"{chave}_pie")
        if dir_["pct_on"].notna().any() and dir_["pct_pn"].notna().any() and dir_["pct_pn"].fillna(0).sum() > 0:
            top = dir_.head(8)
            fig2 = go.Figure([go.Bar(y=top["nm"].str.slice(0, 32), x=top[c], orientation="h", name=n)
                              for c, n in (("pct_on", "% das ON"), ("pct_pn", "% das PN"), ("pct", "% do total"))])
            fig2.update_layout(height=320, barmode="group", margin=dict(t=30, b=10, l=10, r=10),
                               xaxis_ticksuffix="%", title="Direito de voto (ON) × capital (PN e total)",
                               legend=dict(orientation="h", y=-0.15), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig2, width="stretch", key=f"{chave}_bar")
    vis = dir_.rename(columns={"nm": "Acionista", "pct": "% total", "pct_on": "% ON", "pct_pn": "% PN",
                               "ctrl": "Controlador"})
    with st.expander("Tabela de acionistas diretos"):
        st.dataframe(vis, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="%.2f%%") for c in ("% total", "% ON", "% PN")})
    st.caption(f"Fonte: Formulário de Referência (CVM Dados Abertos, posição acionária, item 15.1), referência {ref}. "
               "Setas = participação no capital total; borda grossa = controlador; níveis acima do 1º são os acionistas "
               "dos acionistas, como a companhia informa a cadeia de controle. Free float: ações em circulação "
               "informadas no FRE. Esquema e gráficos montados aqui (cálculo próprio).")


# ================================================================== tela: modelo de negócio e histórico (curadoria)
@st.cache_data(max_entries=200, show_spinner=False)
def _curadoria(raiz: str, mt: float) -> dict | None:
    import yaml
    p = CURADORIA / f"{raiz.upper()}.yaml"
    if not p.exists():
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8")) or None


def secao_modelo(raiz: str, nome: str):
    st.subheader("Modelo de negócio e breve histórico")
    p = CURADORIA / f"{str(raiz).upper()}.yaml"
    c = _curadoria(str(raiz), p.stat().st_mtime if p.exists() else 0)
    if not c:
        st.info(f"Texto de {nome} em curadoria: as empresas entram aos poucos, começando pelas maiores e pelas "
                "acompanhadas no Price Discovery.")
        return
    if c.get("modelo_negocio"):
        st.markdown("**Como a empresa ganha dinheiro**")
        st.markdown(str(c["modelo_negocio"]).strip())
    if c.get("segmentos"):
        st.markdown("**Principais negócios**")
        st.markdown("\n".join(f"- {s}" for s in c["segmentos"]))
    if c.get("historico"):
        st.markdown("**Breve histórico**")
        st.markdown("\n".join(f"- **{h.get('ano', '')}** — {h.get('fato', '')}" if isinstance(h, dict) else f"- {h}"
                              for h in c["historico"]))
    fontes = c.get("fontes") or []
    st.caption("Texto de curadoria do Price Discovery, redigido a partir das fontes: " +
               ("; ".join(f"[{f.get('nome', f.get('url'))}]({f.get('url')})" if isinstance(f, dict) else str(f)
                          for f in fontes) or "—") + (f". Revisado em {c['revisado_em']}." if c.get("revisado_em") else "."))


# ================================================================== composição dos índices (Ibovespa, S&P 500, Nasdaq)
B3_INDICES = "https://sistemaswebb3-listados.b3.com.br/indexProxy/indexCall/GetPortfolioDay"


def _carteira_b3_ao_vivo(indice: str = "IBOV") -> pd.DataFrame:
    """Plano B, se o arquivo do coletor (mercado.py) ainda não existir: carteira do dia direto da B3."""
    import base64
    import json
    import requests
    payload = {"language": "pt-br", "pageNumber": 1, "pageSize": 200, "index": indice, "segment": "2"}
    arg = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    r = requests.get(f"{B3_INDICES}/{arg}", timeout=30,
                     headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "application/json"})
    r.raise_for_status()
    d = r.json()
    d = json.loads(d) if isinstance(d, str) else d

    def num(t):
        t = str(t or "").strip().replace(".", "").replace(",", ".")
        try:
            return float(t)
        except ValueError:
            return np.nan
    dt = pd.to_datetime(str((d.get("header") or {}).get("date") or ""), dayfirst=True, errors="coerce")
    c = pd.DataFrame([{"data": dt if pd.notna(dt) else pd.Timestamp.today().normalize(), "indice": indice,
                       "ticker": str(x.get("cod") or "").strip().upper(), "empresa_b3": str(x.get("asset") or ""),
                       "tipo": str(x.get("type") or ""), "setor_b3": str(x.get("segment") or "").strip(),
                       "peso": num(x.get("part")) / 100, "qtd_teorica": num(x.get("theoricalQty"))}
                      for x in d.get("results") or []])
    if len(c):
        c["setor_b3"] = c["setor_b3"].replace("", np.nan).ffill().fillna("")
    return c


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def carteira_ibov(versao: tuple = ()) -> pd.DataFrame:
    """Fotos diárias da carteira do Ibovespa (coletor mercado.py); sem o arquivo, a carteira de hoje direto da B3."""
    a = MERC / "carteira_ibov.parquet"
    c = pd.read_parquet(a) if a.exists() else pd.DataFrame()
    if c.empty:
        try:
            c = _carteira_b3_ao_vivo("IBOV")
        except Exception:  # noqa: BLE001
            return pd.DataFrame()
    c["data"] = pd.to_datetime(c["data"])
    return c


@st.cache_data(max_entries=2, show_spinner=False)
def raiz_para_cnpj(versao: tuple = ()) -> dict:
    """Raiz do ticker (4 letras) -> CNPJ, pelo arquivo de valor de mercado mais recente."""
    arqs = sorted(MERC.glob("vm_ev_*.parquet"))
    if not arqs:
        return {}
    m = pd.read_parquet(arqs[-1], columns=["cnpj", "raiz"]).drop_duplicates("raiz", keep="last")
    return dict(zip(m["raiz"].astype(str), m["cnpj"].astype(str).str.zfill(14)))


def secao_composicao(comp: pd.DataFrame, nome_indice: str, rotulo_periodo: str, ret_indice: float | None,
                     chave: str, nota_pesos: str, max_padrao: int = 150):
    """Mapa de calor da composição de um índice. comp: tk, empresa, setor, peso (participação no fim do período, em
    fração) e variacao (variação no período; NaN = sem dado). Área = participação; cor = variação; setores coloridos
    pela variação ponderada pela participação no INÍCIO do período (peso ÷ (1 + variação), renormalizado), que é a
    ponderação que reproduz o retorno do índice com quantidades constantes."""
    c = comp.dropna(subset=["peso"]).copy()
    c = c[c["peso"] > 0]
    if c.empty:
        st.info(f"Composição do {nome_indice} indisponível.")
        return
    c["peso"] = c["peso"] / c["peso"].sum()
    for col_, vazio in (("setor", "Sem setor"), ("empresa", ""), ("tk", "?")):
        c[col_] = c[col_].astype("object").where(c[col_].notna(), vazio).astype(str).replace({"": vazio, "nan": vazio})
    com = c["variacao"].notna()
    cobertura = float(c.loc[com, "peso"].sum())
    c["peso_ini"] = np.where(com, c["peso"] / (1 + c["variacao"]), np.nan)
    c["peso_ini"] = c["peso_ini"] / np.nansum(c["peso_ini"]) if com.any() else np.nan
    c["contrib"] = c["peso_ini"] * c["variacao"]
    implicito = float(np.nansum(c["contrib"])) if com.any() else np.nan

    k1, k2, k3 = st.columns(3)
    k1.metric("Ações na carteira" if nome_indice == "Ibovespa" else "Empresas no índice", f"{len(c)}")
    if ret_indice is not None and np.isfinite(ret_indice):
        k2.metric(f"{nome_indice} no período (fechamento oficial)", f"{ret_indice:+.2%}")
    k3.metric("Retorno implícito pela carteira (cálculo próprio)", f"{implicito:+.2%}" if np.isfinite(implicito) else "n/d",
              help="Σ (participação no início do período × variação de cada ação). A diferença para o fechamento do "
                   "índice vem de mudanças de carteira no período, dividendos de ações de mesma empresa com classes "
                   "diferentes, ações sem dado e, nos EUA, da aproximação dos pesos pelo valor de mercado total.")

    n_max = len(c)
    if len(c) > 60:
        n_max = st.slider("Ações no mapa (as de maior participação)", 30, len(c), min(max_padrao, len(c)), 10,
                          key=f"{chave}_n")
    m = c.nlargest(n_max, "peso")
    ids, par, lab, val, cor, hov, pes, ctb = [], [], [], [], [], [], [], []
    for s_, g in m.groupby("setor"):
        gi = g[g["variacao"].notna()]
        ids.append(f"S|{s_}"); par.append(""); lab.append(s_); val.append(g["peso"].sum())
        cor.append(float(gi["contrib"].sum() / gi["peso_ini"].sum()) if len(gi) else 0.0)
        hov.append(f"{len(g)} ações"); pes.append(g["peso"].sum()); ctb.append(gi["contrib"].sum())
        for r in g.itertuples():
            ids.append(f"T|{r.tk}"); par.append(f"S|{s_}"); lab.append(r.tk); val.append(r.peso)
            cor.append(r.variacao if pd.notna(r.variacao) else 0.0)
            hov.append(r.empresa + ("" if pd.notna(r.variacao) else " (sem variação no período)"))
            pes.append(r.peso); ctb.append(r.contrib if pd.notna(r.contrib) else np.nan)
    lim = float(np.nanquantile(np.abs(m["variacao"]), 0.9)) if m["variacao"].notna().any() else 0.01
    lim = lim or 0.01
    marcas = {nome_indice: ret_indice} if ret_indice is not None and np.isfinite(ret_indice) else {}
    lim = max(lim, *(abs(x) * 1.15 for x in marcas.values())) if marcas else lim
    ctb_txt = np.array([f"{x * 100:+.2f} p.p." if pd.notna(x) else "n/d" for x in ctb], dtype=object)
    fig = go.Figure(go.Treemap(
        ids=ids, parents=par, labels=lab, values=val, branchvalues="total",
        customdata=np.column_stack([np.array(cor, dtype=float), hov, np.array(pes, dtype=float), ctb_txt]),
        texttemplate="<b>%{label}</b><br>%{customdata[2]:.2%}<br>%{customdata[0]:+.2%}",
        hovertemplate="<b>%{label}</b><br>%{customdata[1]}<br>Participação: %{customdata[2]:.2%}<br>"
                      "Variação: %{customdata[0]:+.2%}<br>Contribuição: %{customdata[3]}<extra></extra>",
        marker=dict(colors=cor, colorscale=ESCALA, cmid=0, cmin=-lim, cmax=lim, showscale=False),
        tiling=dict(pad=1), pathbar=dict(visible=True)))
    fig.update_layout(height=640, margin=dict(t=30, b=10, l=10, r=10),
                      title=f"Composição do {nome_indice} — {rotulo_periodo} — área: participação no índice")
    st.plotly_chart(fig, width="stretch", key=f"{chave}_fig")
    regua(lim, marcas, chave=f"{chave}_regua")
    st.caption(nota_pesos + f" Cor = variação no período (mesma régua de cores do mapa acima); setores coloridos pela "
               "variação ponderada pela participação no início do período. Cada bloco mostra participação e variação. "
               f"Ações com variação no período: {cobertura:.1%} do índice"
               + (f"; o mapa mostra as {n_max} maiores ({m['peso'].sum():.1%} do índice)" if n_max < len(c) else "")
               + ". Clique num setor para ampliar. Contribuição e retorno implícito: cálculo próprio.")

    st.markdown("**Peso e contribuição por setor**")
    ps = c.groupby("setor").agg(peso=("peso", "sum"), contrib=("contrib", "sum"), n=("tk", "size")).sort_values("peso")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(y=ps.index, x=ps["peso"], orientation="h", name="Participação no índice",
                          marker_color="#64748b", text=[f"{x:.1%}" for x in ps["peso"]], textposition="outside"))
    fig2.add_trace(go.Bar(y=ps.index, x=ps["contrib"], orientation="h", name="Contribuição para o retorno",
                          marker_color=["#15803d" if x >= 0 else "#b91c1c" for x in ps["contrib"].fillna(0)],
                          text=[f"{x * 100:+.2f} p.p." for x in ps["contrib"].fillna(0)], textposition="outside",
                          xaxis="x2"))
    fig2.update_layout(height=max(360, 30 * len(ps)), barmode="overlay", showlegend=True,
                       legend=dict(orientation="h", y=-0.12), margin=dict(t=40, b=20, l=10, r=40),
                       xaxis=dict(tickformat=".0%", title="Participação", domain=[0, 0.48]),
                       xaxis2=dict(tickformat="+.1%", title="Contribuição", domain=[0.52, 1], anchor="y"))
    st.plotly_chart(fig2, width="stretch", key=f"{chave}_set")

    t1, t2 = st.columns(2)
    cfg = {"tk": "Ticker", "empresa": "Empresa", "setor": "Setor",
           "peso": st.column_config.NumberColumn("Participação", format="percent"),
           "variacao": st.column_config.NumberColumn("Variação", format="percent"),
           "contrib_pp": st.column_config.NumberColumn("Contribuição (p.p.)", format="%+.2f")}
    tab = c.assign(contrib_pp=c["contrib"] * 100)[["tk", "empresa", "setor", "peso", "variacao", "contrib_pp"]]
    t1.markdown("**Maiores contribuições positivas**")
    t1.dataframe(tab.nlargest(10, "contrib_pp"), hide_index=True, width="stretch", column_config=cfg)
    t2.markdown("**Maiores contribuições negativas**")
    t2.dataframe(tab.nsmallest(10, "contrib_pp"), hide_index=True, width="stretch", column_config=cfg)
    with st.expander(f"Carteira completa do {nome_indice} ({len(tab)})"):
        st.dataframe(tab.sort_values("peso", ascending=False), hide_index=True, width="stretch", column_config=cfg,
                     height=min(700, 38 + 35 * len(tab)))
    st.download_button(f"⬇️ Composição do {nome_indice} (CSV)",
                       tab.sort_values("peso", ascending=False).to_csv(index=False, sep=";", decimal=",")
                       .encode("utf-8-sig"), file_name=f"composicao_{_n(nome_indice).lower().replace(' ', '_')}.csv",
                       mime="text/csv", key=f"{chave}_csv")
