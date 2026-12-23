"""BeeChat — Chainlit geliştirme arayüzü (herkese açık yayın için API + Open WebUI kullanın).

Çalıştırma: pip install -r requirements-chainlit.txt && chainlit run app.py
Bu arayüz kimlik doğrulama ve hız sınırı içermez; yalnızca yerel/test amaçlıdır.
"""
import chainlit as cl
from chainlit.input_widget import Select

from rag import guard, llm
from rag.citations import fix_stream
from rag.context import source_label, sources_footer, unique_sources
from rag.pipeline import RAGPipeline
from rag.situation import DurumAnalizoru

_rag: RAGPipeline | None = None
_analiz: DurumAnalizoru | None = None


def get_rag() -> RAGPipeline:
    global _rag
    if _rag is None:
        _rag = RAGPipeline()
    return _rag


def get_analiz() -> DurumAnalizoru:
    global _analiz
    if _analiz is None:
        _analiz = DurumAnalizoru(retriever=get_rag().retriever)
    return _analiz


@cl.on_chat_start
async def start():
    await cl.ChatSettings([
        Select(id="mod", label="Mod", values=["Mevzuat Arama", "Durum Analizi"], initial_value="Mevzuat Arama")
    ]).send()
    await cl.Message(content=guard.REPLY_GREETING, author="BeeChat").send()


@cl.on_settings_update
async def settings_update(settings: dict):
    cl.user_session.set("mod", settings["mod"])


@cl.on_message
async def main(message: cl.Message):
    soru = message.content.strip()
    mod = cl.user_session.get("mod", "Mevzuat Arama")
    if soru.lower().startswith("durum:"):
        soru, mod = soru[6:].strip(), "Durum Analizi"

    previous = cl.user_session.get("previous")
    verdict = guard.screen(soru, previous)
    if verdict.allowed:
        verdict = await cl.make_async(guard.classify_query)(verdict.query, None, verdict.followup)
    if not verdict.allowed:
        await cl.Message(content=verdict.reply, author="BeeChat").send()
        return
    cl.user_session.set("previous", soru)

    async with cl.Step(name="Mevzuat arama", type="retrieval") as step:
        if mod == "Durum Analizi":
            prep = await cl.make_async(get_analiz().prepare)(soru)
            step.input = "\n".join(f"• {q}" for q in prep.meta["queries"])
        else:
            prep = await cl.make_async(get_rag().prepare)(verdict.query)
        step.output = f"{len(prep.chunks)} madde bulundu"

    if not guard.relevance_ok(prep.chunks):
        await cl.Message(content=guard.REPLY_NO_SOURCE, author="BeeChat").send()
        return

    msg = cl.Message(content="", author="BeeChat")
    await msg.send()
    thinking = ""
    stream = fix_stream(llm.stream(prep.system, prep.user), prep.chunks)
    while True:
        item = await cl.make_async(next)(stream, None)
        if item is None:
            break
        token, kind = item
        if kind == "thinking":
            thinking += token
        else:
            await msg.stream_token(token)
    if thinking:
        async with cl.Step(name="Düşünce süreci", type="llm") as step:
            step.output = thinking
    await msg.stream_token(sources_footer(prep.chunks))
    msg.elements = [
        cl.Text(name=source_label(rc), content=rc.chunk.content, display="side")
        for rc in unique_sources(prep.chunks)
    ]
    await msg.update()
