"""
Tela de login do Price Discovery Scanning (BR e USA): só entra quem estiver na lista de e-mails.

Tudo é configurado nos Secrets de cada app no Streamlit; nenhum e-mail ou chave fica no GitHub:
    [auth]    credencial de login do Google (redirect_uri, cookie_secret, client_id, client_secret, server_metadata_url)
    [acesso]  emails = ["pessoa@gmail.com", ...]

Sem as seções [auth] e [acesso], a tela fica desligada e o app continua aberto como antes.
Com qualquer uma das duas, o acesso é fechado; se a configuração estiver incompleta, ninguém entra.
"""
import streamlit as st

CHAVES_AUTH = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")


def _secao(nome):
    """Seção dos Secrets como dict; None se não existir."""
    try:
        if nome not in st.secrets:
            return None
    except FileNotFoundError:          # app sem nenhum Secret
        return None
    valor = st.secrets[nome]
    return dict(valor) if hasattr(valor, "keys") else {}


def _emails(acesso):
    lista = acesso.get("emails", [])
    if isinstance(lista, str):
        lista = lista.replace(";", ",").split(",")
    return {str(e).strip().lower() for e in lista if str(e).strip()}


def exigir_login(nome_app):
    """Interrompe o app (st.stop) se o visitante não estiver autorizado."""
    auth, acesso = _secao("auth"), _secao("acesso")
    if auth is None and acesso is None:
        return
    permitidos = _emails(acesso or {})
    if not permitidos or any(not (auth or {}).get(c) for c in CHAVES_AUTH):
        st.title(nome_app)
        st.error("Acesso fechado: a configuração do login está incompleta.")
        st.stop()

    if not st.user.get("is_logged_in", False):
        st.title(nome_app)
        st.write("Este app tem acesso restrito. Entre com a conta Google que foi autorizada.")
        st.button("Entrar com Google", type="primary", on_click=st.login)
        st.stop()

    email = str(st.user.get("email") or "").strip().lower()
    if st.user.get("email_verified") is not True or email not in permitidos:
        st.title(nome_app)
        st.error("Acesso não autorizado para esta conta.")
        st.write(f"Você entrou como {email or 'conta sem e-mail'}. Se deveria ter acesso, fale com o responsável pelo app.")
        st.button("Sair e usar outra conta", on_click=st.logout)
        st.stop()

    with st.sidebar:
        st.caption(f"Conectado como {email}")
        st.button("Sair", on_click=st.logout, key="acesso_sair")
