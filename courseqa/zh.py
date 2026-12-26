"""Maximum-forward matching for Python vocabulary, Han bigram fallback, Latin tokens."""
import re
import unicodedata
from courseqa.retrieval import tokenize

# The sources are English. These general course terms expand Chinese tokens at query time.
LEXICON = {
    "赋值":"assignment bind", "变量":"name", "变量名":"name", "名字":"name",
    "对象":"object", "类型":"type", "绑定":"bind binds", "实例":"instance isinstance",
    "内置":"", "整数":"integer int", "浮点数":"float", "数字":"numeric", "转换":"converts",
    "文本":"text string", "整除":"floor division", "除法":"division", "取余":"remainder",
    "余数":"remainder", "字符串":"string strings", "字符":"characters", "不可变":"immutable",
    "下标":"indexing", "索引":"index indexing", "负数":"negative", "切片":"slice slicing",
    "原地":"original", "原始":"original", "格式化":"formatting", "表达式":"expression expressions",
    "列表":"list lists", "添加":"adds append", "追加":"append", "扩展":"extend",
    "可变":"mutable", "有序":"ordered", "嵌套":"nested", "复制":"copy", "引用":"refer",
    "别名":"aliasing", "浅拷贝":"shallow copy", "深拷贝":"deep copy", "拷贝":"copy",
    "元组":"tuple", "逗号":"comma", "解包":"unpacking", "字典":"dictionary",
    "键值对":"key value pairs items", "键":"key keys", "缺失":"missing absent",
    "集合":"set sets", "交集":"intersection", "并集":"union", "重复":"distinct",
    "哈希":"hashable", "成员":"membership", "元素":"elements item",
    "条件":"conditions", "分支":"branch", "真假":"boolean", "布尔":"boolean",
    "序列":"sequences", "映射":"mappings", "空":"empty", "短路":"short circuit",
    "循环":"loop", "迭代":"iteration", "遍历":"iterate iterates", "计数器":"counter",
    "步长":"step", "停止":"stop", "边界":"stop", "跳过":"skips", "退出":"exits",
    "函数":"function", "声明":"declares", "定义":"defined", "参数":"argument parameters",
    "形参":"parameters", "作用域":"scope local", "局部":"local", "全局":"global",
    "返回值":"return returns", "返回":"return returns", "默认":"default", "调用":"calls",
    "默认参数":"default arguments", "求值":"evaluates", "异常":"exception exceptions",
    "抛出":"raises", "捕获":"catch", "清理":"cleanup", "输入":"input", "解析":"parsed",
    "文件":"file", "关闭":"close", "读取":"reading", "失败":"fails", "上下文管理器":"context manager",
    "和":"", "的":"", "了":"", "是":"", "什么":"", "如何":"", "怎样":"", "请问":"",
}
MAX = max(map(len, LEXICON))


def chinese_terms(text):
    for run in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold()):
        if run.isascii():
            yield from tokenize(run)
            if run in {"and", "or", "in", "for", "with", "is"}:
                yield run
            continue
        i = 0
        while i < len(run):
            for n in range(min(MAX, len(run)-i), 0, -1):
                term = run[i:i+n]
                if term in LEXICON:
                    if LEXICON[term]:
                        yield term
                        yield from LEXICON[term].split()
                    i += n
                    break
            else:
                if i+1 < len(run):
                    yield run[i:i+2]
                i += 1
