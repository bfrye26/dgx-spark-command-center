export default async function QwenSingleSystem() {
  const mergeSystemFragments = (system) => {
    if (!Array.isArray(system) || system.length <= 1) return
    const merged = system
      .map((s) => (typeof s === "string" ? s : String(s ?? "")))
      .map((s) => s.trim())
      .filter(Boolean)
      .join("\n\n")
    system.splice(0, system.length, merged || "")
  }

  const collapseMessageSystems = (messages) => {
    if (!Array.isArray(messages) || messages.length === 0) return
    const indexes = []
    for (let i = 0; i < messages.length; i++) {
      const role = messages[i]?.info?.role
      if (role === "system" || role === "developer") indexes.push(i)
    }
    if (indexes.length <= 1) {
      if (indexes.length === 1 && indexes[0] !== 0) {
        const [m] = messages.splice(indexes[0], 1)
        messages.unshift(m)
      }
      return
    }
    const texts = []
    for (const index of indexes) {
      for (const part of messages[index]?.parts || []) {
        if (part?.type === "text" && part.text) texts.push(String(part.text).trim())
      }
    }
    for (let i = indexes.length - 1; i >= 0; i--) messages.splice(indexes[i], 1)
    messages.unshift({
      info: { role: "system" },
      parts: [{ type: "text", text: texts.filter(Boolean).join("\n\n") }]
    })
  }

  return {
    "experimental.chat.system.transform": async (_input, output) => {
      mergeSystemFragments(output.system)
    },
    "experimental.chat.messages.transform": async (_input, output) => {
      collapseMessageSystems(output.messages)
    }
  }
}
