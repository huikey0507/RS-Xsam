#!/bin/bash
# 修复网络访问问题的脚本

echo "=========================================="
echo "网络访问诊断和修复工具"
echo "=========================================="
echo ""

# 检查端口监听
echo "1. 检查端口监听状态："
if netstat -tlnp 2>/dev/null | grep -q ":7860 " || ss -tlnp 2>/dev/null | grep -q ":7860 "; then
    echo "   ✅ 端口7860正在监听"
    netstat -tlnp 2>/dev/null | grep ":7860 " || ss -tlnp 2>/dev/null | grep ":7860 "
else
    echo "   ❌ 端口7860未监听"
    exit 1
fi
echo ""

# 检查防火墙
echo "2. 检查防火墙规则："
echo "   INPUT链策略："
iptables -L INPUT -n 2>/dev/null | head -3
echo ""

# 添加防火墙规则（如果需要）
echo "3. 配置防火墙规则（允许7860端口）："
if iptables -C INPUT -p tcp --dport 7860 -j ACCEPT 2>/dev/null; then
    echo "   ✅ 防火墙规则已存在"
else
    echo "   ⚠️  添加防火墙规则..."
    iptables -I INPUT -p tcp --dport 7860 -j ACCEPT 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "   ✅ 防火墙规则已添加"
        echo "   ⚠️  注意：此规则在重启后会失效，如需永久生效，请保存规则："
        echo "      iptables-save > /etc/iptables/rules.v4"
    else
        echo "   ❌ 添加防火墙规则失败（可能需要root权限）"
    fi
fi
echo ""

# 检查服务状态
echo "4. 检查服务状态："
if pgrep -f "web_demo.py" > /dev/null; then
    echo "   ✅ Web Demo服务正在运行"
    ps aux | grep "web_demo.py" | grep -v grep | head -1 | awk '{print "   PID: " $2 ", 命令: " substr($0, index($0,$11))}'
else
    echo "   ❌ Web Demo服务未运行"
fi
echo ""

# 获取服务器IP
echo "5. 服务器网络信息："
SERVER_IP=$(hostname -I | awk '{print $1}' 2>/dev/null || ip addr show | grep -oP 'inet \K[\d.]+' | grep -v '^127\.' | head -1)
if [ -n "$SERVER_IP" ]; then
    echo "   📍 服务器IP: $SERVER_IP"
    echo "   🌐 访问地址: http://$SERVER_IP:7860"
else
    echo "   ⚠️  无法获取服务器IP"
fi
echo ""

# 测试本地访问
echo "6. 测试本地访问："
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 3 http://localhost:7860 2>/dev/null)
if [ "$HTTP_CODE" = "200" ]; then
    echo "   ✅ 本地访问正常 (HTTP $HTTP_CODE)"
else
    echo "   ❌ 本地访问失败 (HTTP $HTTP_CODE)"
fi
echo ""

# 云服务器提示
echo "=========================================="
echo "重要提示："
echo "=========================================="
echo "如果这是云服务器（阿里云/腾讯云/AWS等），"
echo "还需要在云控制台配置安全组规则："
echo ""
echo "1. 登录云服务器控制台"
echo "2. 找到安全组配置"
echo "3. 添加入站规则："
echo "   - 协议: TCP"
echo "   - 端口: 7860"
echo "   - 源: 0.0.0.0/0 (或指定IP)"
echo "   - 动作: 允许"
echo ""
echo "=========================================="
echo "访问地址："
echo "=========================================="
echo "本地访问: http://localhost:7860"
echo "内网访问: http://$SERVER_IP:7860"
echo ""
echo "如果已启用share功能，请查看服务日志获取公网链接"
echo "=========================================="

