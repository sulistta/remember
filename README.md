# remember

Transcreve as suas calls (Meet, Discord, qualquer app) em tempo real, no terminal, em português.
Roda **100% no seu computador**: depois de baixar o modelo, nada usa a internet e nenhum áudio é gravado.

Serve para acompanhar a conversa, recuperar o que você perdeu e copiar o trecho que precisa.

```
● AO VIVO 12:34                                    Cliente ████··  Você ······
── Cliente Acme ───────────────────────────────────────────────────────────────
16:38:15 Cliente  precisamos mudar o filtro de data
16:38:19 Você     qual o prazo
16:38:20 Cliente  para segunda-feira, e também exportar em csv…
───────────────────────────────────────────────────────────────────────────────
q sair  p pausar/retomar  m mudo no seu mic  c copiar 60s  C copiar tudo  ? ajuda
```

## Instalação

Precisa de Linux com PipeWire e WirePlumber, Python 3.11+ e `wl-clipboard` (ou `xclip`, no X11).

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
ln -s "$PWD/bin/remember" ~/.local/bin/   # opcional: permite chamar só `remember`
remember                                  # na primeira vez, oferece baixar o modelo (71 MB)
```

## Uso

```bash
remember                          # abre a tela e começa a transcrever
remember --title "Cliente Acme"   # dá nome à sessão
remember --ephemeral              # não salva nada em disco
```

| Tecla | Ação |
|---|---|
| `q` | sair (duas vezes; salva a sessão) |
| `p` | pausar / retomar (descarta a frase em andamento) |
| `m` | mutar só o seu microfone na transcrição (não afeta a call) |
| `c` / `C` | copiar os últimos 60 s / a sessão inteira |
| `/` | buscar, sem se importar com acentos (`Esc` limpa) |
| `f` | mostrar só Cliente, só Você ou todos |
| `v` | texto simples, para selecionar com o mouse |
| `i` | dispositivos de áudio e arquivo da sessão |
| `↑ ↓ PgUp PgDn g G` | rolar; `G` ou `End` volta ao vivo |
| `?` | ajuda |

As sessões ficam em `~/.local/share/remember/sessions/`, em Markdown, legíveis só pelo seu usuário.
Cada fala é gravada assim que termina, então fechar o terminal no meio da call não perde nada.

### Em segundo plano

```bash
remember start            # transcreve sem tela
remember                  # abre a tela dessa transcrição (q só fecha a tela, Q encerra)
remember stop             # encerra e salva
remember status           # estado, dispositivos e problemas
remember tail --seconds 120 --speaker cliente
remember copy             # copia os últimos 60 s
remember install-shortcuts   # Super+Alt+C global no GNOME = remember copy
```

### Outros

```bash
remember sessions                  # lista as sessões salvas
remember sessions --prune-days 30  # apaga as com mais de 30 dias
remember devices                   # dispositivos de áudio
remember test-wav audio.wav        # testa o modelo em um arquivo
```

## Áudio

- **Cliente** é tudo que toca na sua saída de áudio; **Você** é o seu microfone.
- A captura segue o dispositivo padrão do sistema. Trocar de fone no meio da call funciona sozinho.
- `--sink` e `--source` fixam um dispositivo (nomes em `remember devices`). Se ele sumir, a captura
  espera por ele e avisa; nunca grava outro no lugar.
- Use fone: com caixa de som, o microfone capta o cliente. A tela avisa quando isso acontece.

## Privacidade na tela

O terminal aparece se você compartilhar a tela inteira; compartilhe só a janela ou a aba. Quando há
compartilhamento ativo, o topo mostra `[TELA COMPARTILHADA]`. O PipeWire não informa se é a tela
inteira ou uma janela.

## Configuração (opcional)

`~/.config/remember/config.json`. Opção desconhecida ou inválida é erro, não é ignorada.

| Opção | Padrão | |
|---|---|---|
| `sink`, `source` | `"auto"` | dispositivo fixo |
| `chunk_ms` | `320` | `160` responde antes, `640` erra um pouco menos (baixe com `download-model --chunk-ms`) |
| `sessions_dir`, `model_dir` | em `~/.local/share/remember` | pastas |
| `pipewire_app_name` | `"audio-capture"` | nome mostrado no mixer |
| `num_threads` | `1` | mais threads gastam mais CPU sem ganho neste modelo |

## Como funciona

```
pw-cat (cliente) ─┐                                              ┌─ Markdown
pw-cat (você) ────┴─ detector de voz ─ reconhecedor ─ sessão ────┴─ socket local ─ tela / comandos
pw-dump (eventos) ── dispositivos ligados e compartilhamento ────────┘
```

- `audio.py`: captura e grafo do PipeWire. O WirePlumber é quem liga a captura ao dispositivo certo.
- `transcriber.py`: quando uma fala começa, termina ou é dividida. Se alguém interrompe, a fala é
  separada naquele ponto para o histórico ficar na ordem real.
- `engine.py`: junta tudo e atende os clientes. Erro interno encerra salvando, com o motivo na tela.
- `session.py`: histórico e arquivo. `view.py` e `tui.py`: layout e interação.

Modelo: [`lgris/zipformer-m-streaming-pt-telefonia`](https://huggingface.co/lgris/zipformer-m-streaming-pt-telefonia),
fixado por revisão e SHA-256. Escreve em minúsculas, sem pontuação e com números por extenso. Confira a
licença dele antes de redistribuir. O detector de voz é o [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).

## Testes

```bash
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
```
