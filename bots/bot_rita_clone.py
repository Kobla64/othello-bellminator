"""Bot simulador da equipe Rita (2ª colocada do 1º turno) para testes locais."""

from bots.bot_jupiter_clone import BotCloneInimigo


def cria_jogador() -> BotCloneInimigo:
    """Cria e retorna o simulador da equipe Rita."""
    return BotCloneInimigo("Rita")
