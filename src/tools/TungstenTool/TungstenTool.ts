import type { Tool } from '../../Tool.js'

export const TungstenTool: Tool = {
  name: 'Tungsten',
  async description() {
    return 'Unavailable in this build.'
  },
  async prompt() {
    return ''
  },
  inputJSONSchema: {
    type: 'object',
    properties: {},
    additionalProperties: false,
  },
  userFacingName() {
    return 'Tungsten'
  },
  isEnabled() {
    return false
  },
  isReadOnly() {
    return true
  },
  needsPermissions() {
    return false
  },
  async call() {
    return {
      type: 'result',
      data: 'TungstenTool is unavailable in this build.',
      resultForAssistant: 'TungstenTool is unavailable in this build.',
    }
  },
}
