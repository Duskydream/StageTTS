/** 与后端 _PROJECT_ID_RE 保持一致：项目名同时是 workspace 文件夹名。 */
export const PROJECT_NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;

export function validateProjectName(
  value: string,
  currentId: string,
  existingIds: string[],
): string | null {
  const name = value.trim();
  if (!name) return "项目名不能为空";
  if (!PROJECT_NAME_RE.test(name)) return "仅允许字母、数字、下划线或连字符（1~64 位）";
  if (name === currentId) return "项目名未变更";
  if (existingIds.includes(name)) return "已存在同名项目";
  return null;
}
