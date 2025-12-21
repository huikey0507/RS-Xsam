#!/bin/bash
# 检查Web Demo服务器状态的诊断脚本

echo "=========================================="
echo "Web Demo 服务器诊断工具"
echo "=========================================="
echo ""

# 检查进程
echo "1. 检查进程状态："
if pgrep -f "web_demo.py" > /dev/null; then
    echo "   ✅ Web Demo进程正在运行"
    ps aux | grep -E "web_demo|gradio" | grep -v grep | head -1
else
    echo "   ❌ Web Demo进程未运行"
fi
echo ""

# 检查端口
echo "2. 检查端口7860状态："
if netstat -tlnp 2>/dev/null | grep -q ":7860 " || ss -tlnp 2>/dev/null | grep -q ":7860 "; then
    echo "   ✅ 端口7860正在监听"
    netstat -tlnp 2>/dev/null | grep ":7860 " || ss -tlnp 2>/dev/null | grep ":7860 "
else
    echo "   ❌ 端口7860未被占用"
fi
echo ""

# 检查本地访问
echo "3. 测试本地访问："
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:7860 2>/dev/null)
if [ "$HTTP_CODE" = "200" ]; then
    echo "   ✅ 本地访问正常 (HTTP $HTTP_CODE)"
else
    echo "   ❌ 本地访问失败 (HTTP $HTTP_CODE)"
fi
echo ""

# 获取服务器IP
echo "4. 服务器网络信息："
SERVER_IP=$(hostname -I | awk '{print $1}' 2>/dev/null || ip addr show | grep -oP 'inet \K[\d.]+' | grep -v '^127\.' | head -1)
if [ -n "$SERVER_IP" ]; then
    echo "   📍 服务器IP: $SERVER_IP"
    echo "   🌐 远程访问地址: http://$SERVER_IP:7860"
else
    echo "   ⚠️  无法获取服务器IP"
fi
echo ""

# 访问建议
echo "=========================================="
echo "访问建议："
echo "=========================================="
echo "1. 本地访问: http://localhost:7860"
echo "2. 本地访问: http://127.0.0.1:7860"
if [ -n "$SERVER_IP" ]; then
    echo "3. 远程访问: http://$SERVER_IP:7860"
fi
echo ""
echo "如果无法访问，请检查："
echo "- 防火墙是否允许7860端口"
echo "- 浏览器控制台是否有错误信息"
echo "- 网络连接是否正常"
echo ""
echo "如需公网访问，请修改 run_web_demo.sh 中的 ENABLE_SHARE=true"
echo "=========================================="

